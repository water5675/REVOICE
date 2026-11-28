import os
# ClearerVoice's super-resolution model uses @torch.jit.script; on Windows/CUDA the TorchScript
# fuser compiles kernels at run time (NVRTC), which fails on many setups. Run it as plain PyTorch.
os.environ.setdefault("PYTORCH_JIT", "0")
# reduce fragmentation when chunks of different sizes are processed back to back
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path


def default_cache():
    base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".cache")
    return os.path.join(base, "REVOICE", "engine-cache")


def main(argv=None):
    ap = argparse.ArgumentParser(description="REVOICE Deep Restore engine")
    ap.add_argument("--job", required=True)
    ap.add_argument("--check", action="store_true", help="only verify that dependencies import")
    args = ap.parse_args(argv)
    job = json.loads(Path(args.job).read_text())

    logging.basicConfig(filename=job.get("log"), level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # native crashes (access violations in CUDA/torch) leave no Python traceback: dump stacks to the log
    import faulthandler
    _fh = open(job["log"], "a") if job.get("log") else sys.stderr
    faulthandler.enable(file=_fh, all_threads=True)
    log = logging.getLogger("revoice")
    prog_file = job.get("progress")

    def progress(frac, msg):
        if prog_file:
            tmp = prog_file + ".tmp"
            Path(tmp).write_text(json.dumps({"fraction": float(frac), "message": msg, "time": time.time()}))
            os.replace(tmp, prog_file)
        log.info("%.0f%% %s", 100 * frac, msg)

    try:
        import numpy as np
        import soundfile as sf
        from .pipeline import restore

        x, sr = sf.read(job["input"], dtype="float32", always_2d=True)
        x = x.T.copy()
        if sr != 48000:
            raise ValueError(f"engine expects 48 kHz input, got {sr}")
        t0 = time.time()
        y, report = restore(x, sr, job, progress, job.get("cache_dir") or default_cache())
        assert y.shape == x.shape, (y.shape, x.shape)
        if not np.all(np.isfinite(y)):
            raise RuntimeError("non-finite output")
        sf.write(job["output"], y.T, sr, subtype="FLOAT")
        report["seconds"] = round(time.time() - t0, 1)
        report["realtime_factor"] = round((x.shape[1] / sr) / max(1e-3, time.time() - t0), 2)
        if job.get("report"):
            Path(job["report"]).write_text(json.dumps(report, indent=1))
        progress(1.0, "Done")
        return 0
    except Exception as e:
        log.error("engine failed: %s\n%s", e, traceback.format_exc())
        if job.get("report"):
            Path(job["report"]).write_text(json.dumps({"error": f"{type(e).__name__}: {str(e).strip().splitlines()[-1] if str(e).strip() else ''}"}))
        return 1


if __name__ == "__main__":
    sys.exit(main())

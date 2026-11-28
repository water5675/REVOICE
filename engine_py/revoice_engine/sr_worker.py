"""
Isolated MossFormer2_SR_48K run.  Super-resolution is executed in its own process so that a native
crash inside PyTorch/CUDA (access violation) cannot take down the whole Deep Restore job.

  python -m revoice_engine.sr_worker <in.npy> <out.npy> <cpu|cuda> <log>
"""
import os
import sys

os.environ.setdefault("PYTORCH_JIT", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def main():
    inp, outp, device, logf = sys.argv[1:5]
    import faulthandler
    import logging
    fh = open(logf, "a")
    faulthandler.enable(file=fh, all_threads=True)
    logging.basicConfig(filename=logf, level=logging.INFO, format="%(asctime)s %(levelname)s [sr] %(message)s")
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    from .pipeline import ClearerVoiceStage
    x = np.load(inp)
    stage = ClearerVoiceStage("speech_super_resolution", "MossFormer2_SR_48K")
    if device == "cpu":
        stage.on_cpu = True
    y = stage(x)
    np.save(outp, y.astype(np.float32))
    return 0


if __name__ == "__main__":
    sys.exit(main())

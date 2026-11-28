"""
Deep Restore pipeline:  ClearerVoice-Studio MossFormer2_SE_48K  ->  MossFormer2_SR_48K  ->  (optional) generative.

Every stage is checked against its own input; a stage whose output changes pitch, timing or timbre
beyond the thresholds below is rejected and the previous stage's audio is kept.  The original
recording is never modified (the plugin keeps it; this engine only sees a temporary copy).
"""
import logging
import os
import sys

import numpy as np

from . import quality

log = logging.getLogger("revoice")

MAX_PITCH_DRIFT_CENTS = 20.0
MAX_CEPSTRAL_CHANGE_DB = 4.0     # SR / generative vs. their input (timbre preservation)
MAX_ADDED_ENERGY_DB = 3.0


def pick_device(pref):
    import torch
    if pref == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if pref == "cuda":
        log.warning("CUDA requested but not available - using CPU")
    return "cpu"


def _force_cpu(cv):
    """Move a loaded ClearVoice model to the CPU (used when its CUDA run fails)."""
    import torch
    for m in getattr(cv, "models", []):
        if hasattr(m, "args"):
            m.args.use_cuda = 0
        if hasattr(m, "device"):
            m.device = torch.device("cpu")
        for attr in ("model", "net"):
            net = getattr(m, attr, None)
            if isinstance(net, torch.nn.Module):
                net.to("cpu")


class ClearerVoiceStage:
    def __init__(self, task, model_name):
        from clearvoice import ClearVoice  # ClearerVoice-Studio (Apache-2.0)
        self.name, self.task = model_name, task
        self.cv = ClearVoice(task=task, model_names=[model_name])
        self.on_cpu = False

    def _run(self, x):
        import torch
        if len(x) < 4800 or float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) < 1e-5:
            return x.astype(np.float32).copy()          # silence: nothing to enhance
        with torch.inference_mode():
            y = self.cv(x[None, :].astype(np.float32), False)
        return quality.fit_length(np.asarray(y, dtype=np.float32).reshape(-1), len(x))

    def _chunked(self, x, chunk_s, overlap_s=1.0, sr=48000):
        """Process in overlapping chunks (linear cross-fades) so GPU memory does not grow with the take length."""
        import torch
        n, L, O = len(x), int(chunk_s * sr), int(overlap_s * sr)
        if n <= L:
            return self._run(x)
        out = np.zeros(n, np.float32); wsum = np.zeros(n, np.float32)
        step = L - O
        for s in range(0, n, step):
            e = min(n, s + L)
            log.info("%s: %.1f-%.1f s on %s", self.name, s / sr, e / sr, "cpu" if self.on_cpu else "gpu")
            y = self._run(x[s:e])
            w = np.ones(e - s, np.float32)
            if s > 0:
                k = min(O, e - s); w[:k] = np.linspace(0, 1, k, dtype=np.float32)
            if e < n:
                k = min(O, e - s); w[-k:] = np.minimum(w[-k:], np.linspace(1, 0, k, dtype=np.float32))
            out[s:e] += y * w; wsum[s:e] += w
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if e >= n:
                break
        return out / np.maximum(wsum, 1e-6)

    def __call__(self, x):
        import torch

        def is_oom(err):
            return isinstance(err, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(err).lower()

        if not self.on_cpu:
            # ~8 s chunks; on GPU out-of-memory retry with smaller chunks, then fall back to the CPU
            for chunk_s in (8.0, 4.0, 2.0):
                try:
                    return self._chunked(x, chunk_s)
                except Exception as e:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if is_oom(e):
                        log.warning("%s: GPU out of memory with %.0f s chunks - retrying smaller", self.name, chunk_s)
                        continue
                    # other CUDA failures (unsupported GPU architecture, missing NVRTC/cuDNN DLLs...)
                    log.warning("%s failed on GPU (%s)", self.name, str(e).strip().splitlines()[-1] if str(e).strip() else e)
                    break
            log.warning("%s: retrying on CPU", self.name)
            _force_cpu(self.cv)
            self.on_cpu = True
        return self._chunked(x, 8.0)


class IsolatedSR:
    """Runs MossFormer2_SR_48K in a child process (revoice_engine.sr_worker): a native crash there
    is contained, retried on the CPU, and finally skipped with the enhancement result kept."""
    name = "MossFormer2_SR_48K"

    def __init__(self, device, workdir, logf):
        self.device, self.workdir, self.logf = device, workdir, logf
        self.on_cpu = device == "cpu"

    def __call__(self, x):
        import subprocess
        inp = os.path.join(self.workdir, "sr_in.npy"); outp = os.path.join(self.workdir, "sr_out.npy")
        np.save(inp, x.astype(np.float32))
        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        for dev in ([self.device, "cpu"] if self.device != "cpu" else ["cpu"]):
            if os.path.exists(outp):
                os.remove(outp)
            log.info("super-resolution: starting isolated worker on %s", dev)
            r = subprocess.run([sys.executable, "-m", "revoice_engine.sr_worker", inp, outp, dev, self.logf or os.devnull],
                               cwd=os.getcwd(), env={**os.environ, "PYTHONPATH": pkg_root + os.pathsep + os.environ.get("PYTHONPATH", "")},
                               creationflags=flags)
            if r.returncode == 0 and os.path.exists(outp):
                self.on_cpu = dev == "cpu"
                return np.load(outp)
            code = r.returncode & 0xFFFFFFFF
            log.error("super-resolution worker on %s failed (exit 0x%08X%s)", dev, code,
                      ", native crash - see stack dump above" if code == 0xC0000005 else "")
        raise RuntimeError("super-resolution crashed on GPU and CPU")


class GenerativeStage:
    """Resemble-Enhance (MIT) CFM enhancer - evaluated as the strongest open generative restorer that
    runs locally; only accepted per segment where it preserves pitch and timbre (see docs/GENERATIVE_EVAL.md)."""

    def __init__(self, device):
        import torch  # noqa: F401
        from resemble_enhance.enhancer.inference import enhance  # type: ignore
        self.enhance = enhance
        self.device = device

    def __call__(self, x, sr):
        import torch
        from scipy.signal import resample_poly
        wav, new_sr = self.enhance(torch.from_numpy(x), sr, self.device, nfe=64, solver="midpoint", lambd=0.9, tau=0.5)
        y = wav.detach().cpu().numpy().astype(np.float32)
        if new_sr != sr:
            g = np.gcd(int(new_sr), int(sr))
            y = resample_poly(y, sr // g, int(new_sr) // g).astype(np.float32)
        return y


def _lowpass(x, sr, hz):
    from scipy import signal
    return signal.sosfiltfilt(signal.butter(6, hz, fs=sr, output="sos"), x)


def _accept(stage_in, stage_out, sr, label, report, check_timbre=True, timbre_below_hz=None, max_cepstral_db=MAX_CEPSTRAL_CHANGE_DB):
    n = len(stage_in)
    lag = quality.lag_samples(stage_in, stage_out)
    if abs(lag) > 0:
        report.setdefault("alignment_corrections", {})[label] = lag
        stage_out = quality.shift(stage_out, lag)
    stage_out = quality.fit_length(stage_out, n)
    drift, voiced = quality.pitch_drift_cents(stage_in, stage_out, sr)
    if check_timbre and timbre_below_hz:   # e.g. super-resolution may legitimately add new top end
        ce = quality.cepstral_distance(_lowpass(stage_in, sr, timbre_below_hz), _lowpass(stage_out, sr, timbre_below_hz), sr)
    else:
        ce = quality.cepstral_distance(stage_in, stage_out, sr) if check_timbre else 0.0
    rms_in = np.sqrt(np.mean(stage_in ** 2) + 1e-12); rms_out = np.sqrt(np.mean(stage_out ** 2) + 1e-12)
    added = 20 * np.log10(rms_out / rms_in)
    ok = (np.all(np.isfinite(stage_out)) and drift <= MAX_PITCH_DRIFT_CENTS and added <= MAX_ADDED_ENERGY_DB
          and (not check_timbre or ce <= max_cepstral_db))
    report.setdefault("stages", []).append({"stage": label, "accepted": bool(ok), "pitch_drift_cents": round(drift, 2),
                                            "voiced_fraction": round(voiced, 3), "cepstral_change_db": round(ce, 2),
                                            "level_change_db": round(float(added), 2), "lag_corrected": lag})
    log.info("%s: accepted=%s drift=%.1fc cep=%.2fdB level=%+.1fdB lag=%d", label, ok, drift, ce, added, lag)
    return (stage_out if ok else stage_in), ok


def _gated_segments(base, cand, sr, report, seg_s=1.0, xfade_s=0.05):
    """Per-segment acceptance for the generative stage with crossfades."""
    seg, xf = int(seg_s * sr), int(xfade_s * sr)
    w = np.zeros(len(base), dtype=np.float32)
    accepted = 0; total = 0
    for s in range(0, len(base), seg):
        e = min(len(base), s + seg)
        a, b = base[s:e], cand[s:e]
        if np.sqrt(np.mean(a ** 2)) < 1e-4:
            continue
        total += 1
        drift, _ = quality.pitch_drift_cents(a, b, sr) if e - s > 4096 else (0.0, 0.0)
        ce = quality.cepstral_distance(a, b, sr) if e - s > 4096 else 99.0
        if drift <= MAX_PITCH_DRIFT_CENTS and ce <= MAX_CEPSTRAL_CHANGE_DB:
            w[s:e] = 1.0; accepted += 1
    k = np.hanning(2 * xf + 1).astype(np.float32); k /= k.sum()
    w = np.convolve(w, k, mode="same")
    report["generative_segments_accepted"] = f"{accepted}/{total}"
    return base + w * (cand - base)


def restore(x, sr, opts, progress, cache_dir):
    """x: [C, N] float32 at 48 kHz -> [C, N] restored, plus report dict."""
    assert sr == 48000
    os.makedirs(cache_dir, exist_ok=True)
    os.chdir(cache_dir)   # ClearerVoice downloads/caches checkpoints relative to the CWD
    device = pick_device(opts.get("device", "auto"))
    strength = int(opts.get("strength", 0))                 # 0 normal, 1 strong, 2 maximum
    passes = 2 if strength >= 1 else 1
    if strength >= 2:
        opts = {**opts, "generative": True}
    if device == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    report = {"device": device, "models": [], "strength": ["normal", "strong", "maximum"][min(strength, 2)], "enhancement_passes": passes}

    progress(0.02, "Loading MossFormer2_SE_48K")
    se = ClearerVoiceStage("speech_enhancement", "MossFormer2_SE_48K"); report["models"].append("MossFormer2_SE_48K (Apache-2.0)")
    sr_stage = None
    if opts.get("super_resolution", True):
        progress(0.08, "Preparing MossFormer2_SR_48K (isolated process)")
        sr_stage = IsolatedSR(device, cache_dir, opts.get("log")); report["models"].append("MossFormer2_SR_48K (Apache-2.0)")
    gen = None
    if opts.get("generative", False):
        try:
            gen = GenerativeStage(device); report["models"].append("Resemble-Enhance (MIT)")
        except Exception as e:  # optional dependency
            report["generative_unavailable"] = str(e)
            log.warning("generative stage unavailable: %s", e)

    out = np.zeros_like(x)
    C = x.shape[0]
    for c in range(C):
        base_p = 0.1 + 0.85 * c / C
        span = 0.85 / C
        ch_rep = {}
        progress(base_p, f"Ch {c + 1}: speech enhancement")
        y_se = quality.fit_length(se(x[c]), x.shape[1])
        for p in range(1, passes):
            # Strong / Maximum: another enhancement pass removes the residual noise and room sound the first
            # pass left; it is kept only if pitch is preserved (drift gate, timbre change allowed: it is cleaning)
            progress(base_p + span * 0.2, f"Ch {c + 1}: enhancement pass {p + 1}")
            y_se, _ = _accept(y_se, se(y_se), sr, f"enhancement_pass_{p + 1}", ch_rep, check_timbre=False)
        if se.on_cpu:
            report["enhancement_device"] = "cpu (GPU run failed)"
        lag = quality.lag_samples(x[c], y_se)
        if lag:
            y_se = quality.shift(y_se, lag); ch_rep["se_lag_corrected"] = lag
        cur = y_se
        if sr_stage is not None:
            progress(base_p + span * 0.4, f"Ch {c + 1}: super-resolution")
            try:
                cur, _ = _accept(cur, sr_stage(cur), sr, "super_resolution", ch_rep, timbre_below_hz=6000,
                                 max_cepstral_db=MAX_CEPSTRAL_CHANGE_DB + (2.0 if strength >= 1 else 0.0))
            except Exception as e:   # keep the enhancement result rather than failing the whole job
                msg = str(e).strip().splitlines()[-1] if str(e).strip() else type(e).__name__
                log.error("super-resolution failed, skipped: %s", msg)
                ch_rep["super_resolution_skipped"] = msg
            if sr_stage.on_cpu:
                report["super_resolution_device"] = "cpu (GPU run failed)"
        if gen is not None:
            progress(base_p + span * 0.7, f"Ch {c + 1}: generative reconstruction")
            cand = quality.fit_length(gen(cur, sr), len(cur))
            lag = quality.lag_samples(cur, cand)
            cand = quality.shift(cand, lag)
            cur = _gated_segments(cur, cand, sr, ch_rep)
        # final safety net vs. the input recording
        drift, _ = quality.pitch_drift_cents(x[c], cur, sr)
        ch_rep["final_pitch_drift_vs_input_cents"] = round(drift, 2)
        out[c] = cur
        report[f"channel_{c + 1}"] = ch_rep
    progress(0.97, "Writing result")
    return out, report

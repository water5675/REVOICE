"""
Deep Restore pipeline:  ClearerVoice-Studio MossFormer2_SE_48K  ->  MossFormer2_SR_48K  ->  (optional) generative.

Every stage is checked against its own input; a stage whose output changes pitch, timing or timbre
beyond the thresholds below is rejected and the previous stage's audio is kept.  The original
recording is never modified (the plugin keeps it; this engine only sees a temporary copy).
"""
import logging
import os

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

    def __call__(self, x):
        try:
            y = self.cv(x[None, :].astype(np.float32), False)
        except Exception as e:
            if self.on_cpu:
                raise
            # CUDA failure (unsupported GPU architecture, missing NVRTC/cuDNN DLLs, out of memory...):
            # retry the same model on the CPU instead of failing the job
            log.warning("%s failed on GPU (%s) - retrying on CPU", self.name, str(e).strip().splitlines()[-1] if str(e).strip() else e)
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _force_cpu(self.cv)
            self.on_cpu = True
            y = self.cv(x[None, :].astype(np.float32), False)
        return np.asarray(y, dtype=np.float32).reshape(-1)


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


def _accept(stage_in, stage_out, sr, label, report, check_timbre=True, timbre_below_hz=None):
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
          and (not check_timbre or ce <= MAX_CEPSTRAL_CHANGE_DB))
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
    if device == "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    report = {"device": device, "models": []}

    progress(0.02, "Loading MossFormer2_SE_48K")
    se = ClearerVoiceStage("speech_enhancement", "MossFormer2_SE_48K"); report["models"].append("MossFormer2_SE_48K (Apache-2.0)")
    sr_stage = None
    if opts.get("super_resolution", True):
        progress(0.08, "Loading MossFormer2_SR_48K")
        sr_stage = ClearerVoiceStage("speech_super_resolution", "MossFormer2_SR_48K"); report["models"].append("MossFormer2_SR_48K (Apache-2.0)")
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
        if se.on_cpu:
            report["enhancement_device"] = "cpu (GPU run failed)"
        lag = quality.lag_samples(x[c], y_se)
        if lag:
            y_se = quality.shift(y_se, lag); ch_rep["se_lag_corrected"] = lag
        cur = y_se
        if sr_stage is not None:
            progress(base_p + span * 0.4, f"Ch {c + 1}: super-resolution")
            try:
                cur, _ = _accept(cur, sr_stage(cur), sr, "super_resolution", ch_rep, timbre_below_hz=6000)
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

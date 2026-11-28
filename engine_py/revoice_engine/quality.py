"""Pitch / timing / identity checks used to gate neural outputs (never trust a model blindly)."""
import numpy as np


def lag_samples(ref, est, max_lag=4800):
    n = 1 << int(np.ceil(np.log2(len(ref) + len(est))))
    r = np.fft.irfft(np.conj(np.fft.rfft(ref, n)) * np.fft.rfft(est, n), n)
    cand = np.concatenate([r[-max_lag:], r[: max_lag + 1]])
    return int(np.argmax(np.abs(cand)) - max_lag)


def shift(x, lag):
    """Undo a lag so that est[t] aligns with ref[t]."""
    if lag == 0:
        return x
    y = np.zeros_like(x)
    if lag > 0:
        y[: len(x) - lag] = x[lag:]
    else:
        y[-lag:] = x[: len(x) + lag]
    return y


def fit_length(x, n):
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros(n - len(x), dtype=x.dtype)])


def yin_f0(x, sr, hop=480, win=1536, fmin=60, fmax=1100, thresh=0.15):
    x = np.asarray(x, dtype=np.float64)
    tmax, tmin = int(sr / fmin), int(sr / fmax)
    out = []
    for s in range(0, len(x) - win - tmax, hop):
        fr = x[s:s + win + tmax]
        if np.sum(fr[:win] ** 2) < 1e-7 * win:
            out.append(0.0); continue
        n = 1 << int(np.ceil(np.log2(2 * len(fr))))
        acf = np.fft.irfft(np.conj(np.fft.rfft(fr[:win], n)) * np.fft.rfft(fr, n), n)[: tmax + 1]
        e = np.concatenate([[0.0], np.cumsum(fr ** 2)])
        et = e[np.arange(tmax + 1) + win] - e[np.arange(tmax + 1)]
        d = e[win] + et - 2 * acf
        d[0] = 0
        cm = np.ones_like(d)
        cm[1:] = d[1:] * np.arange(1, len(d)) / np.maximum(np.cumsum(d[1:]), 1e-12)
        idx = np.where(cm[tmin:tmax] < thresh)[0]
        t = idx[0] + tmin if len(idx) else int(np.argmin(cm[tmin:tmax]) + tmin)
        while t + 1 < tmax and cm[t + 1] < cm[t]:
            t += 1
        out.append(sr / t if cm[t] < 0.25 else 0.0)
    return np.array(out)


def pitch_drift_cents(ref, est, sr):
    """Median absolute f0 difference (cents) on frames voiced in both signals, octave errors excluded."""
    a, b = yin_f0(ref, sr), yin_f0(est, sr)
    m = min(len(a), len(b))
    a, b = a[:m], b[:m]
    both = (a > 0) & (b > 0)
    if both.sum() < 5:
        return 0.0, float(both.mean() if m else 0.0)
    c = 1200 * np.abs(np.log2(b[both] / a[both]))
    c = c[np.abs(c - 1200) > 80]
    return (float(np.median(c)) if len(c) else 0.0), float(both.mean())


def cepstral_distance(ref, est, sr, n_ceps=24):
    from scipy import signal
    n = 1024
    _, _, R = signal.stft(ref, sr, nperseg=n, noverlap=n * 3 // 4)
    _, _, E = signal.stft(est, sr, nperseg=n, noverlap=n * 3 // 4)
    cr = np.fft.irfft(np.log(np.abs(R) + 1e-5), axis=0)[1:n_ceps + 1]
    ce = np.fft.irfft(np.log(np.abs(E) + 1e-5), axis=0)[1:n_ceps + 1]
    act = 20 * np.log10(np.abs(R).max(axis=0) + 1e-9) > 20 * np.log10(np.abs(R).max() + 1e-9) - 40
    if not act.any():
        return 0.0
    return float(np.mean((10 / np.log(10)) * np.sqrt(2 * np.sum((cr[:, act] - ce[:, act]) ** 2, axis=0))))


class SpeakerSimilarity:
    """Optional ECAPA-TDNN speaker-embedding cosine similarity (SpeechBrain, Apache-2.0)."""

    def __init__(self, device="cpu", cache_dir=None):
        self.model = None
        try:
            from speechbrain.inference.speaker import EncoderClassifier  # type: ignore
            self.model = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                                        savedir=str(cache_dir) if cache_dir else None,
                                                        run_opts={"device": device})
        except Exception:
            self.model = None

    def available(self):
        return self.model is not None

    def similarity(self, a, b, sr):
        import torch
        from scipy.signal import resample_poly
        a16 = resample_poly(a, 1, sr // 16000).astype(np.float32)
        b16 = resample_poly(b, 1, sr // 16000).astype(np.float32)
        with torch.no_grad():
            ea = self.model.encode_batch(torch.from_numpy(a16)[None]).squeeze()
            eb = self.model.encode_batch(torch.from_numpy(b16)[None]).squeeze()
            return float(torch.nn.functional.cosine_similarity(ea, eb, dim=0))

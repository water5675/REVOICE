"""Shared numpy/scipy helpers for REVOICE test, evaluation and training tools."""
import numpy as np
from scipy import signal

try:
    import soundfile as sf
except ImportError:  # fall back to scipy's WAV I/O
    sf = None
    from scipy.io import wavfile


def load(path, mono=False):
    if sf is not None:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    else:
        sr, x = wavfile.read(str(path))
        if x.dtype == np.int16:
            x = x.astype(np.float32) / 32768.0
        elif x.dtype == np.int32:
            x = x.astype(np.float32) / 2147483648.0
        x = np.atleast_2d(x.astype(np.float32))
        if x.shape[0] != 1 and x.ndim == 2 and x.shape[1] <= 8 and x.shape[0] > x.shape[1]:
            pass
        x = x.reshape(-1, 1) if x.shape[0] == 1 and x.ndim == 2 and x.shape[1] > 8 else x
    x = x.T  # [C, N]
    if mono:
        x = x.mean(axis=0, keepdims=True)
    return x, sr


def save(path, x, sr):
    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    if sf is not None:
        sf.write(str(path), x.T, sr, subtype="FLOAT")
    else:
        wavfile.write(str(path), sr, x.T if x.shape[0] > 1 else x[0])


def resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x
    g = np.gcd(sr_in, sr_out)
    return signal.resample_poly(x, sr_out // g, sr_in // g, axis=-1).astype(np.float32)


# ---------------------------------------------------------------- loudness (ITU-R BS.1770-4)
def _k_weight(x, sr):
    # pre-filter coefficients via bilinear designs matching BS.1770 at any rate
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = np.tan(np.pi * f0 / sr); Vh = 10 ** (G / 20); Vb = Vh ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    b1 = [(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0]
    a1 = [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = np.tan(np.pi * f0 / sr)
    b2 = [1, -2, 1]
    a2 = [1, 2 * (K * K - 1) / (1 + K / Q + K * K), (1 - K / Q + K * K) / (1 + K / Q + K * K)]
    return signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=-1), axis=-1)


def integrated_lufs(x, sr):
    x = np.atleast_2d(x)
    y = _k_weight(x, sr)
    blk, step = int(0.4 * sr), int(0.1 * sr)
    if y.shape[-1] < blk:
        return -70.0
    z = np.array([np.sum(np.mean(y[:, s:s + blk] ** 2, axis=-1)) for s in range(0, y.shape[-1] - blk + 1, step)])
    lk = -0.691 + 10 * np.log10(z + 1e-12)
    z1 = z[lk > -70]
    if len(z1) == 0:
        return -70.0
    rel = -0.691 + 10 * np.log10(z1.mean()) - 10
    z2 = z[(lk > -70) & (lk > rel)]
    return float(-0.691 + 10 * np.log10(z2.mean() + 1e-12)) if len(z2) else -70.0


def match_loudness(x, sr, target_lufs=-23.0):
    l = integrated_lufs(x, sr)
    return (x * 10 ** ((target_lufs - l) / 20)).astype(np.float32), l


# ---------------------------------------------------------------- pitch (YIN, numpy)
def yin_f0(x, sr, hop=480, win=1536, fmin=60, fmax=1100, thresh=0.15):
    x = np.asarray(x, dtype=np.float64)
    tmax, tmin = int(sr / fmin), int(sr / fmax)
    f0, ap = [], []
    for s in range(0, len(x) - win - tmax, hop):
        fr = x[s:s + win + tmax]
        if np.sum(fr[:win] ** 2) < 1e-7 * win:
            f0.append(0.0); ap.append(1.0); continue
        # difference function via FFT autocorrelation
        n = 1 << int(np.ceil(np.log2(2 * len(fr))))
        A = np.fft.rfft(fr[:win], n)
        F = np.fft.rfft(fr, n)
        acf = np.fft.irfft(np.conj(A) * F, n)[: tmax + 1]   # r(t) = sum_{j<W} x_j x_{j+t}
        e = np.cumsum(fr ** 2)
        e0 = e[win - 1]
        et = np.array([e[t + win - 1] - (e[t - 1] if t > 0 else 0) for t in range(tmax + 1)])
        d = e0 + et - 2 * acf  # exact YIN difference function
        d[0] = 0
        cm = np.ones_like(d)
        cs = np.cumsum(d[1:])
        cm[1:] = d[1:] * np.arange(1, len(d)) / np.maximum(cs, 1e-12)
        idx = np.where(cm[tmin:tmax] < thresh)[0]
        if len(idx):
            t = idx[0] + tmin
            while t + 1 < tmax and cm[t + 1] < cm[t]:
                t += 1
        else:
            t = int(np.argmin(cm[tmin:tmax]) + tmin)
        if 1 <= t < tmax:
            a, b, c = cm[t - 1], cm[t], cm[t + 1]
            den = a - 2 * b + c
            sh = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
            sh = float(np.clip(sh, -0.5, 0.5))
        else:
            sh = 0.0
        val = cm[t]
        f0.append(sr / (t + sh) if val < 0.25 else 0.0)
        ap.append(float(val))
    return np.array(f0), np.array(ap)


# ---------------------------------------------------------------- objective metrics
def si_sdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    s = a * ref
    return float(10 * np.log10(np.sum(s ** 2) / (np.sum((est - s) ** 2) + 1e-12)))


def multires_log_spectral_distance(ref, est, sr):
    out = []
    for n in (512, 1024, 2048):
        _, _, R = signal.stft(ref, sr, nperseg=n, noverlap=n * 3 // 4)
        _, _, E = signal.stft(est, sr, nperseg=n, noverlap=n * 3 // 4)
        lr, le = 20 * np.log10(np.abs(R) + 1e-5), 20 * np.log10(np.abs(E) + 1e-5)
        active = lr.max(axis=0) > lr.max() - 60
        out.append(np.sqrt(np.mean((lr[:, active] - le[:, active]) ** 2)))
    return float(np.mean(out))


def cepstral_distance(ref, est, sr, n_ceps=24):
    """Mean cepstral (spectral-envelope / timbre) distance in dB on active frames; a voice-identity proxy."""
    n = 1024
    _, _, R = signal.stft(ref, sr, nperseg=n, noverlap=n * 3 // 4)
    _, _, E = signal.stft(est, sr, nperseg=n, noverlap=n * 3 // 4)
    cr = np.fft.irfft(np.log(np.abs(R) + 1e-5), axis=0)[1:n_ceps + 1]
    ce = np.fft.irfft(np.log(np.abs(E) + 1e-5), axis=0)[1:n_ceps + 1]
    act = 20 * np.log10(np.abs(R).max(axis=0) + 1e-9) > 20 * np.log10(np.abs(R).max() + 1e-9) - 40
    d = (10 / np.log(10)) * np.sqrt(2 * np.sum((cr[:, act] - ce[:, act]) ** 2, axis=0))
    return float(np.mean(d))


def f0_metrics(ref, est, sr):
    fr, _ = yin_f0(ref, sr)
    fe, _ = yin_f0(est, sr)
    m = min(len(fr), len(fe))
    fr, fe = fr[:m], fe[:m]
    both = (fr > 0) & (fe > 0)
    cents = 1200 * np.abs(np.log2(fe[both] / fr[both])) if both.any() else np.array([0.0])
    cents = np.minimum(cents, 1200)
    voiced_ref = fr > 0
    voicing_recall = float(np.mean(fe[voiced_ref] > 0)) if voiced_ref.any() else 1.0
    return {"f0_rmse_cents": float(np.sqrt(np.mean(cents ** 2))), "f0_median_cents": float(np.median(cents)),
            "gross_pitch_error_pct": float(100 * np.mean(cents > 50)), "voicing_recall": voicing_recall}


def lag_samples(ref, est, max_lag=4800):
    n = 1 << int(np.ceil(np.log2(len(ref) + len(est))))
    r = np.fft.irfft(np.conj(np.fft.rfft(ref, n)) * np.fft.rfft(est, n), n)
    cand = np.concatenate([r[-max_lag:], r[: max_lag + 1]])
    return int(np.argmax(np.abs(cand)) - max_lag)

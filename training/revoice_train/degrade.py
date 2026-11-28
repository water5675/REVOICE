"""
Realistic microphone / recording-chain degradation generator for musical vocals.

Each call draws a random chain that mimics what home-studio, laptop, phone and headset recordings
suffer from:  cheap-mic coloration (random parametric EQ, low-cut, proximity bump, HF roll-off),
room reverb, background noise (recorded noise set or synthetic pink/hum/fan/clicks), automatic gain
control pumping, bandwidth limitation / codec-style resampling, and clipping (hard or soft).
The clean input is the training target, so any intentional effect already present in the clean
stems (e.g. a reverb throw on an ad-lib) is learned as something to KEEP.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
from scipy import signal

SR = 48000


@dataclass
class DegradeConfig:
    p_eq: float = 0.9
    p_lowcut: float = 0.5
    p_rolloff: float = 0.6
    p_reverb: float = 0.5
    p_noise: float = 0.85
    snr_db: tuple = (-2.0, 30.0)
    p_agc: float = 0.2
    p_bandlimit: float = 0.3
    p_clip: float = 0.3
    t60: tuple = (0.15, 1.2)
    noise_files: List[str] = field(default_factory=list)
    rir_files: List[str] = field(default_factory=list)


def _peaking(f, q, g):
    A = 10 ** (g / 40); w = 2 * np.pi * f / SR; al = np.sin(w) / (2 * q); c = np.cos(w)
    return np.array([1 + al * A, -2 * c, 1 - al * A]) / (1 + al / A), np.array([1, -2 * c / (1 + al / A), (1 - al / A) / (1 + al / A)])


class Degrader:
    def __init__(self, cfg: DegradeConfig, seed: Optional[int] = None):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self._noise_cache = {}

    # ------------------------------------------------------------ components
    def mic_coloration(self, x):
        r = self.rng
        if r.random() < self.cfg.p_eq:
            for _ in range(r.integers(2, 6)):
                f = np.exp(r.uniform(np.log(120), np.log(12000)))
                b, a = _peaking(f, r.uniform(0.5, 4.0), r.uniform(-10, 10))
                x = signal.lfilter(b, a, x)
        if r.random() < self.cfg.p_lowcut:
            x = signal.sosfilt(signal.butter(int(r.integers(1, 4)), r.uniform(60, 300), "high", fs=SR, output="sos"), x)
        else:   # proximity effect
            b, a = _peaking(r.uniform(100, 250), 0.8, r.uniform(0, 8)); x = signal.lfilter(b, a, x)
        if r.random() < self.cfg.p_rolloff:
            x = signal.sosfilt(signal.butter(int(r.integers(2, 7)), r.uniform(3000, 12000), fs=SR, output="sos"), x)
        return x

    def rir(self):
        r = self.rng
        if self.cfg.rir_files and r.random() < 0.7:
            import soundfile as sf
            h, sr = sf.read(self.cfg.rir_files[r.integers(len(self.cfg.rir_files))], dtype="float32", always_2d=True)
            h = h[:, 0]
            if sr != SR:
                h = signal.resample_poly(h, SR, sr)
            h = h[int(np.argmax(np.abs(h))):]
            return h / (np.abs(h[0]) + 1e-9)
        t60 = r.uniform(*self.cfg.t60)
        n = int(min(2.0, t60 * 1.5) * SR)
        t = np.arange(n) / SR
        tail = r.standard_normal(n) * np.exp(-6.9 * t / t60)
        tail = signal.sosfilt(signal.butter(2, r.uniform(3000, 10000), fs=SR, output="sos"), tail)   # air absorption
        drr = 10 ** (r.uniform(-6, 12) / 20)
        tail[: int(0.002 * SR)] = 0
        h = tail / (np.sqrt(np.sum(tail ** 2)) + 1e-9)
        h[0] = drr
        return h / h[0]

    def noise(self, n):
        r = self.rng
        if self.cfg.noise_files and r.random() < 0.8:
            import soundfile as sf
            f = self.cfg.noise_files[r.integers(len(self.cfg.noise_files))]
            info = sf.info(f)
            start = int(r.integers(0, max(1, info.frames - n)))
            z, sr = sf.read(f, start=start, frames=n, dtype="float32", always_2d=True)
            z = z.mean(axis=1)
            if sr != SR:
                z = signal.resample_poly(z, SR, sr)
            return np.resize(z, n)
        kind = r.integers(4)
        w = r.standard_normal(n)
        if kind == 0:   # pink
            z = signal.lfilter([0.049922, -0.095993, 0.050612, -0.004408], [1, -2.494956, 2.017265, -0.522189], w)
        elif kind == 1:  # mains hum + harmonics
            f0 = r.choice([50.0, 60.0]); t = np.arange(n) / SR
            z = sum(np.sin(2 * np.pi * f0 * k * t + r.uniform(0, 6.28)) / k for k in range(1, 8)) + 0.05 * w
        elif kind == 2:  # fan / computer
            z = signal.sosfilt(signal.butter(2, [r.uniform(80, 300), r.uniform(800, 3000)], "band", fs=SR, output="sos"), w)
        else:            # clicks (keyboard / mouth) over hiss
            z = 0.1 * w
            for _ in range(int(r.integers(5, 40))):
                p = int(r.integers(0, n - 200)); z[p:p + 200] += r.standard_normal(200) * np.exp(-np.arange(200) / 30) * 3
        return z

    def agc(self, x):
        env = signal.lfilter([0.002], [1, -0.998], np.abs(x)) + 1e-4
        target = np.percentile(env, 90)
        g = np.clip(target / env, 0.25, 6.0)
        g = signal.lfilter([0.0005], [1, -0.9995], g)
        return x * g

    def bandlimit(self, x):
        sr2 = int(self.rng.choice([8000, 11025, 16000, 22050, 32000]))
        g = np.gcd(SR, sr2)
        y = signal.resample_poly(signal.resample_poly(x, sr2 // g, SR // g), SR // g, sr2 // g)
        return y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))

    def clip(self, x):
        r = self.rng
        x = x * 10 ** (r.uniform(3, 18) / 20)
        if r.random() < 0.6:
            thr = r.uniform(0.3, 0.99) * np.max(np.abs(x)) / 10 ** (r.uniform(3, 12) / 20)
            return np.clip(x, -thr, thr)
        return np.tanh(x * r.uniform(1, 4)) / r.uniform(1, 4)

    # ------------------------------------------------------------ full chain
    def __call__(self, clean):
        """Returns (degraded, target): both scaled by the same random gain so the model never has to
        guess absolute level, only undo the degradation."""
        r = self.rng
        x = clean.astype(np.float64).copy()
        x = self.mic_coloration(x)
        if r.random() < self.cfg.p_reverb:
            x = signal.fftconvolve(x, self.rir())[: len(x)]
        if r.random() < self.cfg.p_noise:
            z = self.noise(len(x))
            snr = r.uniform(*self.cfg.snr_db)
            g = np.sqrt(np.sum(x ** 2) / (np.sum(z ** 2) * 10 ** (snr / 10) + 1e-12))
            x = x + g * z
        if r.random() < self.cfg.p_agc:
            x = self.agc(x)
        if r.random() < self.cfg.p_bandlimit:
            x = self.bandlimit(x)
        if r.random() < self.cfg.p_clip:
            x = self.clip(x)
        g = 10 ** (r.uniform(-24, 0) / 20) * 0.9 / (np.max(np.abs(x)) + 1e-9)
        return (x * g).astype(np.float32), (clean * g).astype(np.float32)


def list_audio(folder):
    if not folder:
        return []
    return sorted(str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in (".wav", ".flac"))

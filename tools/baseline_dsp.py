#!/usr/bin/env python3
"""
Conventional DSP vocal clean-up chain used as the comparison baseline for REVOICE:
  high-pass 80 Hz -> Wiener spectral noise reduction (noise PSD from the quietest 10 % of frames)
  -> presence/air EQ (+3 dB @ 4 kHz, +2 dB shelf @ 10 kHz) -> 4:1 compressor -> make-up gain.
This is what a typical channel strip / "noise reduction + EQ + compression" approach does.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).parent))
from audio_utils import load, save  # noqa: E402


def peaking(fs, f, q, gdb):
    A = 10 ** (gdb / 40); w = 2 * np.pi * f / fs; al = np.sin(w) / (2 * q); c = np.cos(w)
    b = [1 + al * A, -2 * c, 1 - al * A]; a = [1 + al / A, -2 * c, 1 - al / A]
    return np.array(b) / a[0], np.array(a) / a[0]


def high_shelf(fs, f, gdb, q=0.707):
    A = 10 ** (gdb / 40); w = 2 * np.pi * f / fs; c = np.cos(w); al = np.sin(w) / (2 * q); sA = 2 * np.sqrt(A) * al
    b = [A * ((A + 1) + (A - 1) * c + sA), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sA)]
    a = [(A + 1) - (A - 1) * c + sA, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sA]
    return np.array(b) / a[0], np.array(a) / a[0]


def wiener_nr(x, fs, n=1024, floor_db=-15):
    f, t, X = signal.stft(x, fs, nperseg=n, noverlap=n * 3 // 4)
    P = np.abs(X) ** 2
    e = P.sum(axis=0)
    quiet = e <= np.quantile(e, 0.1)
    N = P[:, quiet].mean(axis=1, keepdims=True) + 1e-12
    snr_post = P / N
    G = np.maximum(1 - 1 / np.maximum(snr_post, 1e-6), 10 ** (floor_db / 20))
    G = signal.lfilter([0.3], [1, -0.7], G, axis=1)           # temporal smoothing
    _, y = signal.istft(G * X, fs, nperseg=n, noverlap=n * 3 // 4)
    return y[: len(x)]


def compressor(x, fs, thr_db=-20, ratio=4, att=0.005, rel=0.08):
    a_a, a_r = np.exp(-1 / (att * fs)), np.exp(-1 / (rel * fs))
    env = 0.0; out = np.empty_like(x)
    for i, v in enumerate(x):
        s = v * v
        env = a_a * env + (1 - a_a) * s if s > env else a_r * env + (1 - a_r) * s
        lvl = 10 * np.log10(env + 1e-12)
        gr = min(0.0, (thr_db - lvl) * (1 - 1 / ratio)) if lvl > thr_db else 0.0
        out[i] = v * 10 ** (gr / 20)
    return out


def process(x, fs):
    y = signal.sosfilt(signal.butter(2, 80, "high", fs=fs, output="sos"), x)
    y = wiener_nr(y, fs)
    b, a = peaking(fs, 4000, 1.0, 3.0); y = signal.lfilter(b, a, y)
    b, a = high_shelf(fs, 10000, 2.0); y = signal.lfilter(b, a, y)
    y = compressor(y, fs)
    return y.astype(np.float32)


if __name__ == "__main__":
    x, fs = load(sys.argv[1])
    save(sys.argv[2], np.stack([process(c, fs) for c in x]), fs)

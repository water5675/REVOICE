#!/usr/bin/env python3
"""
Build the REVOICE degradation test set: muffled, noisy, clipped, reverberant, phone-band and
combined versions of clean vocals, at 44.1 / 48 / 96 kHz, mono and stereo.

Clean sources (in this order of preference):
  1. your own clean musical vocal stems in  tests/audio/clean/*.wav  (recommended: rap, singing,
     melodic rap, harmonies, ad-libs - these are what REVOICE is tuned for)
  2. clean speech from the DeepFilterNet repository assets (--dfn-repo)
  3. a deterministic synthetic sung vocal (source-filter with vibrato, legato notes, breaths) -
     useful for exact pitch / vibrato preservation checks because its f0 is known.

Noise / room: DeepFilterNet assets (freesound noise + simulated RIR, RT60 0.79 s) when available,
otherwise synthetic colored noise and an exponential-decay RIR.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal

from audio_utils import load, save, resample

SR = 48000
rng = np.random.default_rng(1234)


def synth_sung_vocal(seconds=8.0, f0_notes=(220, 247, 262, 294, 262, 247, 220, 196), seed=0):
    r = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    note_len = seconds / len(f0_notes)
    idx = np.minimum((t / note_len).astype(int), len(f0_notes) - 1)
    f0 = np.array(f0_notes, dtype=float)[idx]
    f0 = signal.lfilter([0.002], [1, -0.998], f0 - f0[0]) + f0[0]         # portamento
    f0 *= 1 + 0.012 * np.sin(2 * np.pi * 5.5 * t)                            # vibrato
    phase = np.cumsum(f0 / SR)
    src = 2 * (phase % 1.0) - 1                                              # glottal-ish sawtooth
    pos = (t % note_len) / note_len
    env = np.clip(pos * 25, 0, 1) * np.clip((0.88 - pos) * 25, 0, 1)        # phrased notes
    breath = r.standard_normal(n) * 0.04 * ((pos > 0.9) & (pos < 0.99))
    v = src * env * 0.3 + breath
    for fc, q, g in ((700, 4, 18), (1220, 5, 14), (2600, 6, 10), (3400, 8, 6)):  # formants
        b, a = signal.iirpeak(fc, q, SR)
        v = v + (10 ** (g / 20) - 1) * 0.15 * signal.lfilter(b, a, v)
    v = signal.lfilter(*signal.butter(2, 9000, fs=SR), v)
    return (0.5 * v / np.max(np.abs(v))).astype(np.float32), f0.astype(np.float32)


def synthetic_rir(rt60=0.7, seconds=1.2, seed=3):
    r = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    h = r.standard_normal(n) * np.exp(-6.9 * t / rt60)
    h[0] = 4.0
    return (h / h[0]).astype(np.float32)


def colored_noise(n, seed=5):
    r = np.random.default_rng(seed)
    w = r.standard_normal(n)
    pink = signal.lfilter([0.049922, -0.095993, 0.050612, -0.004408], [1, -2.494956, 2.017265, -0.522189], w)
    hum = 0.3 * sum(np.sin(2 * np.pi * 60 * k * np.arange(n) / SR) / k for k in (1, 2, 3))
    x = pink / np.std(pink) + 0.2 * hum
    return x.astype(np.float32)


def mix_at_snr(clean, noise, snr_db):
    noise = np.resize(noise, clean.shape)
    g = np.sqrt(np.sum(clean ** 2) / (np.sum(noise ** 2) * 10 ** (snr_db / 10) + 1e-12))
    return clean + g * noise


def degrade(clean, kind, noise, rir):
    x = clean.copy()
    if kind == "muffled":
        x = signal.sosfiltfilt(signal.butter(4, 3800, fs=SR, output="sos"), x)
        b, a = signal.iirpeak(350, 1.2, SR); x = x + 0.6 * signal.filtfilt(b, a, x)   # boxy cheap mic
        x = mix_at_snr(x, colored_noise(len(x)), 40)
    elif kind == "noisy":
        x = mix_at_snr(x, noise, 5)
    elif kind == "clipped":
        x = np.clip(x * 4.0, -0.45, 0.45) / 0.45 * 0.9
    elif kind == "reverberant":
        x = signal.fftconvolve(x, rir)[: len(x)]
        x = x * (np.max(np.abs(clean)) / (np.max(np.abs(x)) + 1e-9))
    elif kind == "phone":
        x = signal.sosfiltfilt(signal.butter(6, [300, 3400], btype="band", fs=SR, output="sos"), x)
        x = resample(resample(x, SR, 8000), 8000, SR)[: len(clean)]
        x = mix_at_snr(x, colored_noise(len(x), 9), 25)
    elif kind == "combined":
        x = signal.sosfiltfilt(signal.butter(4, 5000, fs=SR, output="sos"), x)
        x = signal.fftconvolve(x, rir)[: len(x)]
        x = x * (np.max(np.abs(clean)) / (np.max(np.abs(x)) + 1e-9))
        x = mix_at_snr(x, noise, 10)
        x = np.clip(x * 3.0, -0.6, 0.6)
    else:
        raise ValueError(kind)
    x = x.astype(np.float32)
    pk = np.max(np.abs(x))
    return x / pk * 0.9 if pk > 1.0 else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dfn-repo", type=Path, default=None)
    ap.add_argument("--user-clean", type=Path, default=Path("tests/audio/clean"))
    ap.add_argument("--out", type=Path, default=Path("tests/data"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sources = {}
    if args.user_clean.exists():
        for f in sorted(args.user_clean.glob("*.wav")):
            x, sr = load(f, mono=True)
            sources[f.stem] = resample(x[0], sr, SR)[: SR * 20]
    if args.dfn_repo and (args.dfn_repo / "assets" / "clean_freesound_33711.wav").exists():
        x, sr = load(args.dfn_repo / "assets" / "clean_freesound_33711.wav", mono=True)
        sources["speech_dfn"] = resample(x[0], sr, SR)
    sung, f0 = synth_sung_vocal()
    sources["synthetic_sung"] = sung
    low, _ = synth_sung_vocal(seconds=6.0, f0_notes=(110, 123, 131, 147, 131, 110), seed=2)
    sources["synthetic_sung_low"] = low

    if args.dfn_repo and (args.dfn_repo / "assets" / "noise_freesound_2530.wav").exists():
        noise = load(args.dfn_repo / "assets" / "noise_freesound_2530.wav", mono=True)[0][0]
        rir = load(args.dfn_repo / "assets" / "rir_sim_1001_w11.7_l2.6_h2.5_rt60_0.7919.wav", mono=True)[0][0]
        rir = rir[int(np.argmax(np.abs(rir))):]            # align the direct path to t = 0
        rir = rir / np.abs(rir[0])
    else:
        noise = colored_noise(SR * 30, 11)
        rir = synthetic_rir()

    index = []
    for name, clean in sources.items():
        clean = (clean / max(1e-6, np.max(np.abs(clean))) * 0.5).astype(np.float32)
        save(args.out / f"{name}__clean.wav", clean, SR)
        for kind in ("muffled", "noisy", "clipped", "reverberant", "phone", "combined"):
            deg = degrade(clean, kind, noise, rir)
            f = args.out / f"{name}__{kind}.wav"
            save(f, deg, SR)
            index.append({"file": f.name, "clean": f"{name}__clean.wav", "kind": kind, "sr": SR, "channels": 1})
    # sample-rate / channel-format variants (alignment + duration checks)
    base = "synthetic_sung"
    deg = degrade(sources[base] / np.max(np.abs(sources[base])) * 0.5, "noisy", noise, rir)
    for sr in (44100, 96000):
        y = resample(deg, SR, sr)
        save(args.out / f"{base}__noisy_{sr}.wav", y, sr)
        save(args.out / f"{base}__clean_{sr}.wav", resample(sources[base] / np.max(np.abs(sources[base])) * 0.5, SR, sr), sr)
        index.append({"file": f"{base}__noisy_{sr}.wav", "clean": f"{base}__clean_{sr}.wav", "kind": "noisy", "sr": sr, "channels": 1})
    st = np.stack([deg, np.roll(deg, 7) * 0.8])
    save(args.out / f"{base}__noisy_stereo.wav", st, SR)
    index.append({"file": f"{base}__noisy_stereo.wav", "clean": f"{base}__clean.wav", "kind": "noisy", "sr": SR, "channels": 2})
    (args.out / "index.json").write_text(json.dumps(index, indent=2))
    print(f"wrote {len(index)} degraded files from {len(sources)} clean sources to {args.out}")


if __name__ == "__main__":
    main()

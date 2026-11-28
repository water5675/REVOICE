#!/usr/bin/env python3
"""
Prepare and *validate* the pretrained models that ship inside the REVOICE plugin bundle.

DeepFilterNet3 (streaming, torchDF export) -> models/denoiser_model.onnx + manifest.json

Steps
  1. extract the streaming ONNX graph from a DeepFilterNet (grazder/torchDF) checkout
  2. inspect the graph I/O with ONNX Runtime and derive the initial state tensors
  3. MEASURE the end-to-end streaming latency (cross-correlation of input vs. output on speech)
  4. validate quality: SI-SDR improvement on speech + noise at 5 dB SNR must be >= 5 dB,
     the model must be close to transparent on clean speech, and outputs must be finite
  5. write manifest.json (sha256, latency, state init, licence, provenance) with "validated": true
     only when every check passed - the plugin refuses unvalidated models.

Usage:
  python tools/prepare_models.py --dfn-repo /path/to/grazder-DeepFilterNet --out models
"""
import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort


def read_wav(path):
    with wave.open(str(path)) as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    assert sw == 2, "16-bit PCM expected"
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def si_sdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    s = a * ref
    return 10 * np.log10(np.sum(s ** 2) / (np.sum((est - s) ** 2) + 1e-12))


class Streamer:
    STATE_INIT = {
        "erb_norm_state": {"linspace": [-60.0, -90.0]},
        "band_unit_norm_state": {"linspace": [0.001, 0.0001]},
    }

    def __init__(self, model_path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name: [d if isinstance(d, int) else 1 for d in i.shape] for i in self.sess.get_inputs()}
        self.outputs = [o.name for o in self.sess.get_outputs()]
        assert "input_frame" in self.inputs and "enhanced_audio_frame" in self.outputs, (self.inputs, self.outputs)
        self.hop = int(np.prod(self.inputs["input_frame"]))
        self.state_names = [n for n in self.inputs if n != "input_frame" and ("new_" + n) in self.outputs]
        self.reset()

    def reset(self):
        self.states = {}
        for n in self.state_names:
            shape = self.inputs[n]
            v = np.zeros(int(np.prod(shape)), dtype=np.float32)
            init = self.STATE_INIT.get(n)
            if init and "linspace" in init:
                a, b = init["linspace"]
                v = np.linspace(a, b, v.size, dtype=np.float32)
            self.states[n] = v.reshape(shape)

    def run(self, x):
        n = (len(x) // self.hop) * self.hop
        out = np.zeros(n, dtype=np.float32)
        names = ["enhanced_audio_frame"] + ["new_" + s for s in self.state_names]
        for i in range(0, n, self.hop):
            feeds = {"input_frame": x[i:i + self.hop].astype(np.float32)}
            feeds.update(self.states)
            res = self.sess.run(names, feeds)
            out[i:i + self.hop] = res[0]
            for s, v in zip(self.state_names, res[1:]):
                self.states[s] = v
        return out


def measure_latency(streamer, speech, max_lag=8192):
    streamer.reset()
    y = streamer.run(np.concatenate([speech, np.zeros(max_lag, np.float32)]))
    x = speech[: len(y)]
    n = 1 << int(np.ceil(np.log2(len(y) * 2)))
    X = np.fft.rfft(x, n); Y = np.fft.rfft(y, n)
    r = np.fft.irfft(np.conj(X) * Y, n)
    lag = int(np.argmax(r[:max_lag]))
    return lag, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dfn-repo", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tar = args.dfn_repo / "models" / "DeepFilterNet3_torchDF_onnx.tar"
    with tarfile.open(tar) as t:
        member = t.getmember("DeepFilterNet3_torchDF_onnx/denoiser_model.onnx")
        with t.extractfile(member) as src, open(args.out / "denoiser_model.onnx", "wb") as dst:
            shutil.copyfileobj(src, dst)
    model = args.out / "denoiser_model.onnx"

    st = Streamer(model)
    print(f"[dfn] hop={st.hop}, states={len(st.state_names)}: {st.state_names}")

    clean, sr = read_wav(args.dfn_repo / "assets" / "clean_freesound_33711.wav")
    noise, sr2 = read_wav(args.dfn_repo / "assets" / "noise_freesound_2530.wav")
    assert sr == sr2 == 48000
    noise = np.resize(noise, clean.shape)

    lat, y_clean = measure_latency(st, clean)
    print(f"[dfn] measured streaming latency: {lat} samples ({1000 * lat / 48000:.2f} ms)")

    # quality on noisy speech (5 dB SNR)
    g = np.sqrt(np.sum(clean ** 2) / (np.sum(noise ** 2) * 10 ** (5 / 10)))
    noisy = clean + g * noise
    st.reset()
    y = st.run(np.concatenate([noisy, np.zeros(lat + st.hop, np.float32)]))[lat: lat + len(clean)]
    m = min(len(y), len(clean))
    sdr_in, sdr_out = si_sdr(clean[:m], noisy[:m]), si_sdr(clean[:m], y[:m])
    mt = min(len(clean), len(y_clean) - lat)
    transp = si_sdr(clean[:mt], y_clean[lat:lat + mt])
    finite = bool(np.all(np.isfinite(y)))
    print(f"[dfn] SI-SDR noisy {sdr_in:.2f} dB -> enhanced {sdr_out:.2f} dB (+{sdr_out - sdr_in:.2f}); clean-speech transparency {transp:.2f} dB")

    checks = {
        "finite_output": finite,
        "si_sdr_gain_db": round(float(sdr_out - sdr_in), 2),
        "si_sdr_gain_ok": bool(sdr_out - sdr_in >= 5.0),
        "clean_transparency_db": round(float(transp), 2),
        "clean_transparency_ok": bool(transp >= 10.0),
        "latency_plausible": bool(0 < lat < 4096),
    }
    validated = all(v for k, v in checks.items() if k.endswith("_ok") or k in ("finite_output", "latency_plausible"))

    manifest = {
        "format": 1,
        "models": [{
            "id": "deepfilternet3-torchdf-stream",
            "kind": "dfn3_stream",
            "file": model.name,
            "sha256": sha256(model),
            "sample_rate": 48000,
            "hop": st.hop,
            "latency_samples": lat,
            "audio_input": "input_frame",
            "audio_output": "enhanced_audio_frame",
            "state_output_prefix": "new_",
            "state_init": Streamer.STATE_INIT,
            "validated": validated,
            "validation": checks,
            "license": "MIT OR Apache-2.0 (DeepFilterNet, Hendrik Schroeter et al.)",
            "source": "https://github.com/grazder/DeepFilterNet (torchDF streaming export of DeepFilterNet3, models/DeepFilterNet3_torchDF_onnx.tar)",
        }],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    lic = args.out / "licenses"; lic.mkdir(exist_ok=True)
    for f in ("LICENSE-MIT", "LICENSE-APACHE"):
        if (args.dfn_repo / f).exists():
            shutil.copy(args.dfn_repo / f, lic / f"DeepFilterNet-{f}")
    print(json.dumps(manifest, indent=2))
    if not validated:
        print("VALIDATION FAILED", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

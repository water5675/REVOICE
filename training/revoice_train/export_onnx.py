"""
Export a validated RevoiceNet checkpoint to ONNX for the plugin.

  python -m revoice_train.export_onnx --ckpt runs/v1/best.pt --models-dir "%APPDATA%/REVOICE/models"

Checks performed before the manifest is marked "validated": true
  1. validation.json next to the checkpoint exists and passed (revoice_train.validate)
  2. ONNX graph passes onnx.checker
  3. parity: ONNX Runtime frame-by-frame streaming (T=1, explicit state - exactly what the plugin does)
     matches PyTorch full-sequence inference (max error < 1e-3 of signal peak)
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .model import RevoiceNet, N_FFT, HOP, N_BINS, stft


class Streaming(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, spec, h_in):
        return self.m(spec, h_in)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    import onnx
    import onnxruntime as ort

    ckpt = Path(args.ckpt)
    ck = torch.load(ckpt, map_location="cpu")
    cfg = ck["cfg"]
    model = RevoiceNet(cfg["dim"], cfg["n_blocks"]).eval()
    model.load_state_dict(ck["model"])
    name = args.name or f"revoice_{ckpt.parent.name}_ep{ck['epoch']}"
    out_dir = Path(args.models_dir); out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{name}.onnx"

    val_file = ckpt.with_name("validation.json")
    validation = json.loads(val_file.read_text()) if val_file.exists() else {"passed": False, "reason": "not validated"}

    spec = torch.randn(1, 2, 1, N_BINS)
    h = model.initial_state(1)
    kw = dict(input_names=["spec", "h_in"], output_names=["spec_out", "h_out"],
              dynamic_axes={"spec": {2: "T"}, "spec_out": {2: "T"}}, opset_version=17, do_constant_folding=True)
    try:   # classic TorchScript exporter (GRU support is mature there)
        torch.onnx.export(Streaming(model), (spec, h), str(onnx_path), dynamo=False, **kw)
    except TypeError:   # older torch without the `dynamo` argument
        torch.onnx.export(Streaming(model), (spec, h), str(onnx_path), **kw)
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    # ---- parity: torch full sequence vs ORT streaming T=1
    rng = np.random.default_rng(0)
    t = np.arange(48000 * 2) / 48000
    x = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.02 * rng.standard_normal(len(t))).astype(np.float32)
    S = stft(torch.from_numpy(x)[None])
    with torch.no_grad():
        ref, _ = model(S, model.initial_state(1))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    hs = model.initial_state(1).numpy()
    outs = []
    for k in range(S.shape[2]):
        o, hs = sess.run(["spec_out", "h_out"], {"spec": S[:, :, k:k + 1].numpy(), "h_in": hs})
        outs.append(o)
    stream = np.concatenate(outs, axis=2)
    err = float(np.max(np.abs(stream - ref.numpy())) / (np.max(np.abs(ref.numpy())) + 1e-9))
    parity_ok = err < 1e-3
    print(f"streaming parity: max relative error {err:.2e} ({'OK' if parity_ok else 'FAIL'})")

    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    entry = {
        "id": name, "kind": "revoice_spectral", "file": onnx_path.name, "sha256": sha,
        "sample_rate": 48000, "fft_size": N_FFT, "hop": HOP, "window": "sqrt_hann",
        "latency_samples": N_FFT - HOP,
        "audio_input": "spec", "audio_output": "spec_out", "state_pairs": {"h_in": "h_out"},
        "validated": bool(validation.get("passed") and parity_ok),
        "validation": {"quality": validation, "streaming_parity_rel_error": err},
        "license": "Your own model - check the licences of the training data you used",
        "source": f"training/revoice_train ({ckpt})",
    }
    mf = out_dir / "manifest.json"
    manifest = json.loads(mf.read_text()) if mf.exists() else {"format": 1, "models": []}
    manifest["models"] = [m for m in manifest["models"] if m.get("id") != name] + [entry]
    mf.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {onnx_path} and {mf} (validated={entry['validated']})")
    if not entry["validated"]:
        print("NOTE: the plugin ignores models that are not validated. Run revoice_train.validate first.")


if __name__ == "__main__":
    main()

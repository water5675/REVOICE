"""
Quality gate for a trained RevoiceNet checkpoint (must pass before the plugin will load the model).

  python -m revoice_train.validate --ckpt runs/v1/best.pt --clean /data/clean_vocals [--noise ...] [--rir ...]

Measured on held-out vocals with fresh random degradations (fixed seeds):
  SI-SDR gain, multi-resolution log-spectral distance, cepstral (timbre/identity) distance,
  median f0 error and gross pitch errors vs. the clean take, voicing recall, finiteness.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .data import VocalDataset
from .degrade import DegradeConfig, list_audio
from .model import RevoiceNet
from .train import run_model

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from audio_utils import si_sdr, multires_log_spectral_distance, cepstral_distance, f0_metrics  # noqa: E402

GATE = {
    "min_si_sdr_gain_db": 2.0,
    "max_f0_median_cents": 15.0,
    "max_f0_median_increase_cents": 5.0,      # vs. the degraded input
    "max_gross_pitch_error_increase_pct": 2.0,
    "cepstral_must_improve": True,
    "min_voicing_recall": 0.9,
}


def evaluate(model, ds, device, n_items):
    rows = []
    with torch.no_grad():
        for i in range(min(n_items, len(ds))):
            x, t = ds[i]
            y, _ = run_model(model, x[None].to(device))
            y = y[0].cpu().numpy(); x = x.numpy(); t = t.numpy()
            fx, fy = f0_metrics(t, x, 48000), f0_metrics(t, y, 48000)
            rows.append({
                "finite": bool(np.all(np.isfinite(y))),
                "si_sdr_in": si_sdr(t, x), "si_sdr_out": si_sdr(t, y),
                "lsd_in": multires_log_spectral_distance(t, x, 48000), "lsd_out": multires_log_spectral_distance(t, y, 48000),
                "cep_in": cepstral_distance(t, x, 48000), "cep_out": cepstral_distance(t, y, 48000),
                "f0_in": fx["f0_median_cents"], "f0_out": fy["f0_median_cents"],
                "gpe_in": fx["gross_pitch_error_pct"], "gpe_out": fy["gross_pitch_error_pct"],
                "voicing_out": fy["voicing_recall"],
            })
    m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "finite"}
    m["all_finite"] = all(r["finite"] for r in rows)
    m["n"] = len(rows)
    return m


def gate(m):
    checks = {
        "finite": m["all_finite"],
        "si_sdr_gain": m["si_sdr_out"] - m["si_sdr_in"] >= GATE["min_si_sdr_gain_db"],
        "f0_median": m["f0_out"] <= GATE["max_f0_median_cents"],
        "f0_not_worse": m["f0_out"] <= m["f0_in"] + GATE["max_f0_median_increase_cents"],
        "gross_pitch": m["gpe_out"] <= m["gpe_in"] + GATE["max_gross_pitch_error_increase_pct"],
        "timbre_improves": (m["cep_out"] < m["cep_in"]) if GATE["cepstral_must_improve"] else True,
        "voicing": m["voicing_out"] >= GATE["min_voicing_recall"],
    }
    return all(checks.values()), checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--clean", required=True)
    ap.add_argument("--noise", default=None)
    ap.add_argument("--rir", default=None)
    ap.add_argument("--items", type=int, default=200)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ck["cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RevoiceNet(cfg["dim"], cfg["n_blocks"]).to(device).eval()
    model.load_state_dict(ck["model"])
    dcfg = DegradeConfig(**cfg.get("degrade", {}), noise_files=list_audio(args.noise), rir_files=list_audio(args.rir))
    ds = VocalDataset(args.clean, "val", 6.0, degrade_cfg=dcfg, seed=1234)
    m = evaluate(model, ds, device, args.items)
    ok, checks = gate(m)
    res = {"passed": ok, "checks": checks, "metrics": m, "gate": GATE, "checkpoint": str(args.ckpt)}
    out = Path(args.ckpt).with_name("validation.json")
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

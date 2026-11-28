"""
Train RevoiceNet.

  python -m revoice_train.train --config configs/default.yaml --clean /data/clean_vocals --out runs/v1 \
         [--noise /data/noise] [--rir /data/rirs]
"""
import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from .data import VocalDataset
from .degrade import DegradeConfig, list_audio
from .losses import RevoiceLoss
from .model import RevoiceNet, stft, istft


def run_model(model, x):
    spec = stft(x)
    h = model.initial_state(x.shape[0], x.device)
    spec_y, _ = model(spec, h)
    return istft(spec_y, x.shape[-1]), spec_y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "configs" / "default.yaml"))
    ap.add_argument("--clean", required=True)
    ap.add_argument("--noise", default=None)
    ap.add_argument("--rir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dcfg = DegradeConfig(**cfg.get("degrade", {}), noise_files=list_audio(args.noise), rir_files=list_audio(args.rir))
    tr = VocalDataset(args.clean, "train", cfg["segment_seconds"], cfg["items_per_epoch"], degrade_cfg=dcfg)
    va = VocalDataset(args.clean, "val", cfg["segment_seconds"], degrade_cfg=dcfg)
    dl = DataLoader(tr, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["workers"], drop_last=True, persistent_workers=cfg["workers"] > 0)
    dv = DataLoader(va, batch_size=cfg["batch_size"], num_workers=max(0, cfg["workers"] // 2))

    model = RevoiceNet(cfg["dim"], cfg["n_blocks"]).to(device)
    loss_fn = RevoiceLoss(cfg["loss"], device).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and cfg.get("amp", True))
    start, best = 0, float("inf")
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck["epoch"] + 1; best = ck["best"]

    print(f"RevoiceNet: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params, {len(tr.files)} train / {len(va.files)} val files, device {device}")
    for ep in range(start, cfg["epochs"]):
        model.train(); t0 = time.time(); agg = {}
        for it, (x, t) in enumerate(dl):
            x, t = x.to(device), t.to(device)
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                y, spec_y = run_model(model, x)
            y = y.float(); spec_y = spec_y.float()
            loss, parts = loss_fn(y, t, spec_y, stft(t))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            if it % 50 == 0:
                print(f"ep {ep} it {it} loss {float(loss):.4f} " + " ".join(f"{k}={v:.3f}" for k, v in parts.items()), flush=True)
        sched.step()
        model.eval(); vl = 0.0; nv = 0
        with torch.no_grad():
            for x, t in dv:
                x, t = x.to(device), t.to(device)
                y, spec_y = run_model(model, x)
                l, _ = loss_fn(y, t, spec_y, stft(t)); vl += float(l); nv += 1
        vl /= max(1, nv)
        print(f"== epoch {ep}: val {vl:.4f} ({time.time() - t0:.0f}s)")
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": min(best, vl), "cfg": cfg}
        torch.save(ck, out / "last.pt")
        if vl < best:
            best = vl
            torch.save(ck, out / "best.pt")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Objective evaluation + level-matched listening-test kit for REVOICE vs conventional DSP.

For every degraded file in tests/data/index.json:
  * REVOICE Studio  (revoice_cli render --mode studio)
  * REVOICE Live    (revoice_cli render --mode live: real-time bridge, latency-compensated like a DAW's PDC)
  * DSP baseline    (tools/baseline_dsp.py)
Metrics against the clean reference: SI-SDR, multi-resolution log-spectral distance, cepstral
(timbre/identity proxy) distance, f0 RMSE / gross pitch error / voicing recall, duration and
sample alignment (cross-correlation lag), loudness.

Hard requirements (CI fails if violated): output length == input length, alignment lag == 0,
finite output.  Quality numbers are reported, not gated, except that REVOICE must not be worse
than the untouched input on the noisy set (sanity).

Listening kit: every condition is loudness-matched to -23 LUFS (BS.1770) and a blind MUSHRA-style
HTML page (listening/index.html) with randomised, coded conditions is written.
"""
import argparse
import base64
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audio_utils import (load, save, si_sdr, multires_log_spectral_distance, cepstral_distance,  # noqa: E402
                         f0_metrics, lag_samples, integrated_lufs, match_loudness, resample)
import baseline_dsp  # noqa: E402

BASE = {"noise": 0, "recon": 70, "declip": 0, "dereverb": 0, "deharsh": 0, "detail": 0,
        "harmonic": 0, "identity": 70, "breath": 60, "mic": 0}
# "nr"       : DeepFilterNet3 noise removal only (identical for every file)
# "targeted" : the stage(s) a user would reach for on that problem (identical rule per degradation type)
# "all"      : every stage on at once (stress test)
TARGETED = {
    "noisy": {"noise": 80},
    "muffled": {"noise": 40, "detail": 60, "harmonic": 60},
    "clipped": {"noise": 40, "declip": 80},
    "reverberant": {"noise": 50, "dereverb": 60},
    "phone": {"noise": 60, "detail": 50, "harmonic": 70},
    "combined": {"noise": 70, "declip": 60, "dereverb": 50, "detail": 40, "harmonic": 50},
}
ALL = {"noise": 70, "declip": 60, "dereverb": 50, "deharsh": 30, "detail": 40, "harmonic": 50}


def settings_for(cfg, kind):
    s = dict(BASE)
    s.update({"nr": {"noise": 70}, "targeted": TARGETED.get(kind, {}), "all": ALL,
              "strong": {**TARGETED.get(kind, {}), "strength": 1}}[cfg])
    return s


SETTINGS = BASE


def run_cli(cli, inp, out, mode, settings):
    cmd = [str(cli), "render", "--in", str(inp), "--out", str(out), "--mode", mode]
    for k, v in settings.items():
        cmd += [f"--{k}", str(v)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"revoice_cli failed: {r.stdout}\n{r.stderr}")
    return r.stdout.strip()


def metrics(clean, est, sr, n_expected, inp):
    est_m = est.mean(axis=0)
    c = clean.mean(axis=0)
    m = min(len(c), len(est_m))
    out = {
        "length_ok": est.shape[-1] == n_expected,
        "finite": bool(np.all(np.isfinite(est))),
        # timing preservation: each output channel vs. the same input channel (must be exactly 0)
        "lag": max((lag_samples(inp[ch][:m], est[ch][:m]) for ch in range(est.shape[0])), key=abs),
        "si_sdr": si_sdr(c[:m], est_m[:m]),
        "lsd_db": multires_log_spectral_distance(c[:m], est_m[:m], sr),
        "cepstral_dist_db": cepstral_distance(c[:m], est_m[:m], sr),
        "lufs": integrated_lufs(est, sr),
    }
    c48, e48 = (resample(c[:m], sr, 48000), resample(est_m[:m], sr, 48000)) if sr != 48000 else (c[:m], est_m[:m])
    out.update(f0_metrics(c48, e48, 48000))
    return out


def mushra_page(items, out_dir):
    data = base64.b64encode(json.dumps(items).encode()).decode()
    html = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>REVOICE blind listening test</title>
<style>body{font-family:system-ui;background:#12151c;color:#e6e9ef;max-width:980px;margin:auto;padding:24px}
.item{background:#1b2029;border-radius:10px;padding:16px;margin:14px 0}.row{display:flex;align-items:center;gap:12px;margin:6px 0}
button{background:#2a3140;color:#e6e9ef;border:0;border-radius:6px;padding:6px 12px;cursor:pointer}button.ref{background:#4fd1c5;color:#000}
input[type=range]{flex:1}small{color:#7d8596}</style></head><body>
<h1>REVOICE blind listening test (MUSHRA-style)</h1>
<p>All conditions are loudness-matched to -23 LUFS (ITU-R BS.1770), so louder does not win. For each item, compare every
coded condition against the <b>Reference</b> (the clean recording) and rate 0-100 for overall quality AND faithfulness to the
singer (pitch, timing, pronunciation, identity, breaths). One condition is the hidden reference.</p>
<p><small>Use headphones, play conditions as often as you like. Click "Export" at the end to download your ratings with the key.</small></p>
<div id="items"></div><button onclick="exportRes()">Export ratings (JSON)</button>
<script>
const items = JSON.parse(atob("%DATA%")); let cur=null;
function play(src){ if(cur){cur.pause();} cur=new Audio(src); cur.play(); }
const root=document.getElementById('items');
items.forEach((it,i)=>{ const d=document.createElement('div'); d.className='item';
 d.innerHTML=`<h3>Item ${i+1}: ${it.kind}</h3><div class="row"><button class="ref" onclick="play('${it.reference}')">Reference</button></div>`;
 it.conditions.forEach((c,j)=>{ const r=document.createElement('div'); r.className='row';
  r.innerHTML=`<button onclick="play('${c.file}')">Condition ${String.fromCharCode(65+j)}</button><input type=range min=0 max=100 value=50 id="s${i}_${j}"><span id="v${i}_${j}">50</span>`;
  d.appendChild(r); setTimeout(()=>{const s=document.getElementById(`s${i}_${j}`); s.oninput=()=>document.getElementById(`v${i}_${j}`).textContent=s.value;},0);});
 root.appendChild(d);});
function exportRes(){ const res=items.map((it,i)=>({item:it.name,kind:it.kind,ratings:it.conditions.map((c,j)=>({condition:c.label,score:+document.getElementById(`s${i}_${j}`).value}))}));
 const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([JSON.stringify(res,null,2)],{type:'application/json'})); a.download='revoice_listening_results.json'; a.click(); }
</script></body></html>""".replace("%DATA%", data)
    (out_dir / "index.html").write_text(html)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True, type=Path)
    ap.add_argument("--data", type=Path, default=Path("tests/data"))
    ap.add_argument("--out", type=Path, default=Path("tests/results"))
    ap.add_argument("--skip-live", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    listen = args.out / "listening"; listen.mkdir(exist_ok=True)
    index = json.loads((args.data / "index.json").read_text())

    rows, hard_fail, kit = [], [], []
    rnd = random.Random(42)
    for entry in index:
        inp = args.data / entry["file"]
        clean, sr = load(args.data / entry["clean"])
        deg, sr2 = load(inp)
        assert sr == sr2
        n = deg.shape[-1]
        if clean.shape[0] != deg.shape[0]:
            clean = np.repeat(clean[:1], deg.shape[0], axis=0)
        stem = inp.stem
        outputs = {"input": deg}
        logs = {}
        for cfg in ("nr", "targeted", "strong", "all"):
            f = args.out / f"{stem}__revoice_studio_{cfg}.wav"
            logs[f"studio_{cfg}"] = run_cli(args.cli, inp, f, "studio", settings_for(cfg, entry["kind"]))
            outputs[f"revoice_studio_{cfg}"] = load(f)[0]
        if not args.skip_live:
            f = args.out / f"{stem}__revoice_live_targeted.wav"
            logs["live"] = run_cli(args.cli, inp, f, "live", settings_for("targeted", entry["kind"])); outputs["revoice_live_targeted"] = load(f)[0]
        if sr == 48000 and deg.shape[0] == 1:
            # the bare DeepFilterNet3 model (no REVOICE chain), latency-compensated: isolates chain effects
            f = args.out / f"{stem}__dfn_model_only.wav"
            r = subprocess.run([str(args.cli), "dfn", "--in", str(inp), "--out", str(f)], capture_output=True, text=True)
            if r.returncode == 0:
                lat = int(r.stdout.split("latency=")[1].split()[0])
                y = load(f)[0][0]
                y = np.concatenate([y[lat:], np.zeros(n - len(y[lat:]), np.float32)])[:n]
                outputs["dfn_model_only"] = y[None]
        bl = np.stack([baseline_dsp.process(c, sr) for c in deg]); save(args.out / f"{stem}__dsp_baseline.wav", bl, sr)
        outputs["dsp_baseline"] = bl

        for label, y in outputs.items():
            mt = metrics(clean, y, sr, n, deg)
            mt.update({"file": entry["file"], "kind": entry["kind"], "sr": sr, "channels": deg.shape[0], "condition": label})
            rows.append(mt)
            if label.startswith("revoice") and (not mt["length_ok"] or mt["lag"] != 0 or not mt["finite"]):
                hard_fail.append(f"{entry['file']} [{label}]: length_ok={mt['length_ok']} lag={mt['lag']} finite={mt['finite']}")
        (args.out / f"{stem}__log.txt").write_text(json.dumps(logs, indent=2))

        # level-matched listening material (48 kHz mono items only, to keep the kit small)
        if entry["channels"] == 1 and sr == 48000:
            d = listen / stem; d.mkdir(exist_ok=True)
            ref, _ = match_loudness(clean, sr); save(d / "reference.wav", ref, sr)
            conds = [("hidden_reference", clean)] + list(outputs.items())
            rnd.shuffle(conds)
            cl = []
            for j, (label, y) in enumerate(conds):
                ym, _ = match_loudness(y, sr)
                save(d / f"cond_{j}.wav", ym, sr)
                cl.append({"file": f"{stem}/cond_{j}.wav", "label": label})
            kit.append({"name": stem, "kind": entry["kind"], "reference": f"{stem}/reference.wav", "conditions": cl})
        print(f"done {entry['file']}")

    mushra_page(kit, listen)
    (args.out / "metrics.json").write_text(json.dumps(rows, indent=2))

    # ---- summary table: mean per degradation kind and condition
    kinds = sorted({r["kind"] for r in rows}); conds = ["input", "dsp_baseline", "dfn_model_only", "revoice_studio_nr", "revoice_studio_targeted", "revoice_studio_strong", "revoice_live_targeted", "revoice_studio_all"]
    lines = ["# REVOICE evaluation report", "",
             "Conditions: `nr` = DeepFilterNet3 noise removal only (70 %); `targeted` = the stages for that problem",
             "(same rule for every file of a type): " + "; ".join(f"{k}: {v}" for k, v in TARGETED.items()) + "; `all` = every stage on.",
             "Voice Identity 70 %, Breath 60 %, mic profile Transparent throughout.", ""]
    lines += [
             "Higher SI-SDR is better; lower LSD / cepstral distance / pitch error is better. All outputs are compared",
             "with the clean reference at lag 0 (no re-alignment), so any timing error is penalised.", ""]
    for metric, nice in (("si_sdr", "SI-SDR (dB)"), ("lsd_db", "Log-spectral distance (dB)"), ("cepstral_dist_db", "Cepstral distance (dB, timbre/identity proxy)"),
                         ("f0_median_cents", "f0 median error (cents)"), ("gross_pitch_error_pct", "Gross pitch errors >50 c (%)"), ("voicing_recall", "Voicing recall")):
        lines += [f"## {nice}", "", "| degradation | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
        for k in kinds:
            vals = []
            for c in conds:
                v = [r[metric] for r in rows if r["kind"] == k and r["condition"] == c]
                vals.append(f"{np.mean(v):.2f}" if v else "-")
            lines.append(f"| {k} | " + " | ".join(vals) + " |")
        lines.append("")
    lines += ["## Per-file SI-SDR (dB)", "", "| file | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for fname in sorted({r["file"] for r in rows}):
        vals = []
        for c in conds:
            v = [r["si_sdr"] for r in rows if r["file"] == fname and r["condition"] == c]
            vals.append(f"{v[0]:.2f}" if v else "-")
        lines.append(f"| {fname} | " + " | ".join(vals) + " |")
    lines.append("")
    lines += ["## Structural checks (REVOICE outputs)", "", "All outputs: exact length, zero lag, finite." if not hard_fail else "\n".join("- FAIL " + h for h in hard_fail), ""]
    lines += ["Note: `synthetic_sung*` is a source-filter test tone (exact known f0, used for pitch/alignment checks).",
              "DeepFilterNet3 is speech-trained and treats it largely as noise (see `dfn_model_only`); REVOICE's",
              "artifact detector / identity guard then fall back to the input. Judge denoising quality on real vocals",
              "(`speech_dfn` and anything you add in tests/audio/clean), not on the synthetic tone.", ""]
    noisy = [r for r in rows if r["kind"] == "noisy" and r["sr"] == 48000 and r["channels"] == 1 and not r["file"].startswith("synthetic")]
    gain = np.mean([r["si_sdr"] for r in noisy if r["condition"] == "revoice_studio_nr"]) - np.mean([r["si_sdr"] for r in noisy if r["condition"] == "input"])
    lines += [f"Real-vocal noisy-set SI-SDR gain (Studio, noise removal only, vs. input): {gain:+.2f} dB", "",
              "Listening test: open `listening/index.html` (loudness-matched, blind, randomised)."]
    (args.out / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))
    if hard_fail:
        print("HARD FAILURES:\n" + "\n".join(hard_fail)); sys.exit(1)
    if gain < 0:
        print("SANITY FAILURE: REVOICE made the noisy set worse"); sys.exit(1)


if __name__ == "__main__":
    main()

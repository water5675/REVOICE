#!/usr/bin/env python3
"""
Evaluate candidate neural / generative restoration models for severely degraded vocals.

Candidates (each runs only if its package is installed; all are local, free, open-source):
  clearvoice_se      ClearerVoice-Studio MossFormer2_SE_48K               (Apache-2.0)
  clearvoice_se_sr   ... followed by MossFormer2_SR_48K                    (Apache-2.0)
  resemble_enhance   Resemble-Enhance CFM enhancer (generative, 44.1 kHz)  (MIT)
  voicefixer         VoiceFixer (analysis + neural vocoder, 44.1 kHz)      (MIT)

For musical vocals the decisive criteria are fidelity, not only "cleanliness":
pitch (median cents / gross errors), voicing recall (lost notes, breaths), timbre (cepstral
distance) and, if speechbrain is installed, ECAPA speaker similarity to the clean take.

  python tools/evaluate_generative.py --data tests/data --out tests/generative_eval
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "engine_py"))
from audio_utils import load, resample, si_sdr, multires_log_spectral_distance, cepstral_distance, f0_metrics  # noqa: E402


def candidates(device):
    c = {}
    try:
        from revoice_engine.pipeline import ClearerVoiceStage
        se = ClearerVoiceStage("speech_enhancement", "MossFormer2_SE_48K")
        c["clearvoice_se"] = lambda x: se(x)
        srs = ClearerVoiceStage("speech_super_resolution", "MossFormer2_SR_48K")
        c["clearvoice_se_sr"] = lambda x: srs(se(x))
    except Exception as e:
        print("clearvoice unavailable:", e)
    try:
        from revoice_engine.pipeline import GenerativeStage
        g = GenerativeStage(device)
        c["resemble_enhance"] = lambda x: g(x, 48000)
    except Exception as e:
        print("resemble-enhance unavailable:", e)
    try:
        from voicefixer import VoiceFixer
        import torch
        vf = VoiceFixer()

        def run_vf(x):
            import tempfile, soundfile as sf
            with tempfile.TemporaryDirectory() as d:
                sf.write(f"{d}/i.wav", resample(x, 48000, 44100), 44100)
                vf.restore(input=f"{d}/i.wav", output=f"{d}/o.wav", cuda=torch.cuda.is_available(), mode=0)
                y, sr = sf.read(f"{d}/o.wav", dtype="float32")
                return resample(y, sr, 48000)
        c["voicefixer"] = run_vf
    except Exception as e:
        print("voicefixer unavailable:", e)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("tests/data"))
    ap.add_argument("--out", type=Path, default=Path("tests/generative_eval"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from revoice_engine import quality
    spk = quality.SpeakerSimilarity("cuda" if args.device == "cuda" else "cpu")
    index = [e for e in json.loads((args.data / "index.json").read_text()) if e["sr"] == 48000 and e["channels"] == 1]
    cands = candidates(args.device)
    rows = []
    for e in index:
        x = load(args.data / e["file"], mono=True)[0][0]
        t = load(args.data / e["clean"], mono=True)[0][0]
        for name, fn in {"input": lambda v: v, **cands}.items():
            y = np.asarray(fn(x), dtype=np.float32)
            y = quality.fit_length(quality.shift(y, quality.lag_samples(x, y)), len(x))
            r = {"file": e["file"], "kind": e["kind"], "model": name, "si_sdr": si_sdr(t, y),
                 "lsd_db": multires_log_spectral_distance(t, y, 48000), "cepstral_db": cepstral_distance(t, y, 48000), **f0_metrics(t, y, 48000)}
            if spk.available():
                r["speaker_similarity"] = spk.similarity(t, y, 48000)
            rows.append(r)
            print(r)
    (args.out / "results.json").write_text(json.dumps(rows, indent=2))
    keys = ["si_sdr", "lsd_db", "cepstral_db", "f0_median_cents", "gross_pitch_error_pct", "voicing_recall"] + (["speaker_similarity"] if spk.available() else [])
    lines = ["| model | kind | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for m in sorted({r["model"] for r in rows}):
        for k in sorted({r["kind"] for r in rows}):
            sel = [r for r in rows if r["model"] == m and r["kind"] == k]
            if sel:
                lines.append(f"| {m} | {k} | " + " | ".join(f"{np.mean([s[q] for s in sel]):.2f}" for q in keys) + " |")
    (args.out / "SUMMARY.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

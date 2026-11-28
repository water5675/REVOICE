# REVOICE — AI Vocal Reconstruction (VST3, Windows)

REVOICE turns low-quality microphone recordings into cleaner, studio-like musical vocals with
neural restoration (DeepFilterNet3, ClearerVoice-Studio MossFormer2, and an optional custom
REVOICE model you train yourself), combined with purpose-built restoration DSP. It is tuned for rap,
singing, melodic rap, harmonies and ad-libs. It never pitch-corrects, clones or replaces the voice:
every neural output is checked against your recording for pitch drift, lost vocal energy, added
energy and timbre change, with conservative fallback where a check fails.

Everything runs locally. No paid APIs.

## What each control does (all real processing)
| Control | Processing |
|---|---|
| **AI Reconstruction** | Blend of the neural reconstruction over the denoised path: the REVOICE model (Live/Studio, once you have trained and validated one) or ClearerVoice-Studio SE + SR (Deep Restore). Greyed out with the reason when no reconstruction model is available. |
| **Noise Removal** | DeepFilterNet3 (48 kHz streaming ONNX). 0 % = untouched, 100 % = full model output. |
| **De-Reverb** | Late-reverberation spectral suppression with blind T60 estimation. |
| **De-Clipping** | Clipped-plateau detection and least-squares AR (LSAR) interpolation. |
| **De-Harsh** | Dynamic resonance suppression (1.5–12 kHz), 2.5–7 kHz harshness control and a de-esser (5–10 kHz, full strength from ~40 %). |
| **Vocal Detail** | Adaptive matching EQ toward a clear studio-vocal spectrum (up to +12 dB presence/air, trims 80–700 Hz mud, 75 Hz rumble cut) plus a subtle air exciter; never lifts noise-only bands. |
| **Harmonic Recovery** | Bandwidth extension for band-limited takes (cutoff detection + f0-aligned band replication). Deep Restore adds MossFormer2_SR_48K. |
| **Voice Identity** | Limits how far neural stages may change strong vocal bands relative to your recording. |
| **Breath Preservation** | Breath detector that caps noise suppression on breaths. |
| **Leveler** | Rides every phrase to the same loudness (−18 LUFS), gentle 3:1 compression, −1 dB peak limiter. Studio/Deep Restore level with look-ahead over the whole take. |
| **Reference Match** | Drop an acapella you like onto the *Reference Match* box. REVOICE measures its tone curve (25 third-octave bands), sibilance peaks, peak-to-average ratio (crest), median pitch and codec bandwidth — only those numbers are stored (in the project), never the audio. Your vocal is then matched to it: the adaptive EQ moves toward the reference's curve (cuts to −24 dB, boosts up to +11 dB above 200 Hz, never lifts noise, never above the reference's own bandwidth), with a **voice-aware low end** (the reference curve below 400 Hz is shifted by the pitch difference between the two singers, so a deeper voice keeps its body), and the de-esser targets the reference's sibilance peaks. In Studio / Deep Restore a two-stage look-ahead compressor (slow 3:1, fast 4:1) and peak limiter bring the crest factor to the reference's — only as hard as needed. No effects, no reverb, no pitch changes. The slider blends from 0 % (off) to 100 %. |
| **Microphone Profile** | Character curves (Modern Condenser, Warm Tube, Vintage Studio, Broadcast Dynamic, Transparent) or your own **measured CSV**. These are approximations, not emulations of specific microphones — see [docs/MIC_PROFILES.md](docs/MIC_PROFILES.md). |
| **Dry/Wet, Input, Output** | Time-aligned mix and gain. |
| **A / B + Level-matched** | A = original, B = REVOICE; B is gain-matched to A's loudness (running K-weighted in Live, BS.1770 integrated in Preview). |

## Modes
1. **Live** — low-latency restoration while recording. Inference runs on a background worker; the
   latency (measured ≈ 69 ms at 48 kHz with a 256-sample buffer; more with larger buffers; shown in the UI) is reported to FL Studio for compensation.
2. **Studio** — *Capture* a take, *Reconstruct* it offline with larger analysis windows and longer
   de-clipping context, *Preview* in sync with the transport, *Export WAV*.
3. **Deep Restore** — same workflow, reconstruction by the local Python engine (ClearerVoice-Studio
   on CUDA with CPU fallback, optional gated generative stage), then REVOICE's own checks and DSP.

**Already have the vocal recorded?** Drag the file (WAV, AIFF, FLAC, OGG, MP3 — from Explorer or
FL Studio's browser) onto the plugin window, or use *Load file…*. It becomes the take (resampled to
the session rate if needed), the plugin switches to Studio, and you press *Reconstruct*. When it's
done, drag the **"Drag result into FL"** handle onto the playlist, or use *Export WAV*.

Studio and Deep Restore measure the whole take before rendering (two-pass), so the adaptive EQ of
Vocal Detail / Reference Match is right from the first note instead of settling over a few seconds.

The original capture is never modified; Export can write it next to the processed file.
Exports have exactly the captured length and sample alignment (32-bit float WAV, BWF time reference).

## Install
See [docs/INSTALL_WINDOWS.md](docs/INSTALL_WINDOWS.md). Builds come from GitHub Actions
(`.github/workflows/build.yml`) as `REVOICE-Windows-CPU.zip` and `REVOICE-Windows-CUDA.zip`.

## Testing
CI runs, on every push:
* `revoice_cli selftest` — STFT reconstruction, sample-exact round trips at 44.1/48/96 kHz,
  de-clipper SNR gain and zero false detections, pitch tracker, spectral-stage transparency,
  bandwidth extension, minimum-phase mic profiles, and live-engine latency/alignment at 44.1/48/96 kHz.
* `tools/prepare_models.py` — measures DeepFilterNet3's streaming latency and validates its quality.
* `tools/evaluate.py` — muffled, noisy, clipped, reverberant, phone-band and combined vocals
  (mono/stereo, 44.1/48/96 kHz) through REVOICE Studio, REVOICE Live and a conventional DSP chain
  (Wiener NR + EQ + compressor); objective metrics plus a **blind, loudness-matched MUSHRA-style
  listening page**. Put your own clean vocal stems in `tests/audio/clean/` to test with real
  rap/singing material.
* the Windows job loads ONNX Runtime and runs real inference with the Windows build.

## Custom model
[training/README.md](training/README.md): realistic microphone-degradation generator, causal
band-split model, multi-resolution spectral + waveform + pitch-preservation + voice-identity losses,
validation gate, ONNX export with streaming-parity check.

## Licences
[docs/LICENSES.md](docs/LICENSES.md) — note JUCE is AGPLv3 or JUCE licence (free Starter tier).

## Layout
```
src/dsp      resampler, STFT, declipper, spectral vocal processor, pitch/breath/artifact analysis, mic profiles, loudness
src/ai       ONNX Runtime loader (dynamic, CUDA->CPU), model manager (manifest, SHA-256, caching), DFN3 stream, REVOICE model
src/engine   VocalChain, sample-exact round trip, live worker bridge, offline renderer, Deep Restore client
src/plugin   processor, editor, parameters, presets
cli          revoice_cli (self-tests, offline/live renders with the plugin engine)
engine_py    Deep Restore engine (ClearerVoice-Studio, gating), installers
training     RevoiceNet training pipeline
tools        model preparation, test-set generation, DSP baseline, evaluation, generative evaluation
```

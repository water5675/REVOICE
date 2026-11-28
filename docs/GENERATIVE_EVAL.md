# Generative reconstruction for severely degraded vocals - evaluation

## Why this needs care
Discriminative models (DeepFilterNet3, MossFormer2 SE) can only remove what is wrong; they cannot
recreate missing bandwidth or clipped/overdriven harmonics. Generative restorers (vocoders, flow
matching, diffusion, masked token models) can, but they *synthesise* audio, which risks exactly what
REVOICE must not do: changing pitch, smearing timing, altering pronunciation, replacing the
singer's timbre, deleting breaths or "correcting" intentional effects.

## Candidates considered (local, free)
| Candidate | Type | Licence | Notes |
|---|---|---|---|
| ClearerVoice MossFormer2_SR_48K | GAN-style super-resolution | Apache-2.0 | already in Deep Restore; bandwidth only, low identity risk |
| Resemble-Enhance | CFM latent enhancer + vocoder (44.1 kHz) | MIT | strongest open general restorer that runs locally; trained on speech |
| VoiceFixer | ResUNet + neural vocoder (44.1 kHz) | verify | older; known to re-synthesise voice (identity drift) |
| AnyEnhance, MaskSR, Hi-ResLDM, Miipher | masked-token / diffusion | weights not openly available or restrictive at time of writing | cover singing (AnyEnhance) but not usable locally today |

## How REVOICE uses a generative model
Only in **Deep Restore**, only when "Generative stage" is enabled, and only **per 1-second segment**
where the generative output passes all gates against the non-generative result:

* median f0 drift <= 20 cents on frames voiced in both (octave flips excluded),
* cepstral (spectral envelope / timbre) change <= 4 dB,
* no added energy above +3 dB,
* sample-aligned (cross-correlation lag corrected, length enforced).

Rejected segments keep the MossFormer2 result; accepted ones are cross-faded in (50 ms). The plugin
then runs its own artifact detector and identity guard on the result again.

## How to run the evaluation
```
python tools/make_test_vocals.py --dfn-repo <DeepFilterNet checkout> --out tests/data   # add your own stems to tests/audio/clean
python tools/evaluate_generative.py --data tests/data --out tests/generative_eval --device cuda
```
It reports SI-SDR, multi-resolution log-spectral distance, cepstral distance, f0 median error,
gross pitch errors, voicing recall and (with SpeechBrain) ECAPA speaker similarity per degradation
type and model.

## Status
The evaluation has not been run on real singing/rap stems yet - this needs a CUDA machine and your
own clean vocal material. Until it has been run and the numbers support it, the generative stage
stays **off by default** and labelled experimental. Expect Resemble-Enhance (trained on speech) to
be rejected often on sustained sung notes and wide vibrato; that is the gate doing its job.

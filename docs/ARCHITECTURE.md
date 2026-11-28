# Architecture

```
                 audio thread (wait-free)                          worker thread (REVOICE live worker, MMCSS "Pro Audio")
 host block -> input gain -> input ring (abs. sample index) ---->  host->48k resampler -> 48 kHz FIFO -> VocalChain (per channel) -> 48k->host
            \-> dry delay line (L samples)                         writes processed[s] into output ring at the input time s it belongs to
 output <- level-matched A/B <- dry/wet <- processed[t-L] or dry[t-L] (if the worker is late) <-----------------------------+
```

* **Timing**: every processed sample is stored at the absolute input-sample index it belongs to.
  The audio thread plays index `t - L`, where `L` = round-trip latency + scheduling slack, reported
  to the host with `setLatencySamples`. If the worker is late, the identically delayed dry signal is
  used for those samples, so timing can never drift and nothing blocks. In offline bounces
  (`isNonRealtime()`), the audio thread waits for the worker instead, so renders are fully processed.
* **Sample-exact resampling**: host rates are converted to 48 kHz with a rational polyphase
  Kaiser-sinc resampler whose total round-trip delay is forced to an integer number of host samples
  (extra high-rate delay taps), verified by the self-test at 44.1/48/96 kHz.
* **No allocations or inference on the audio thread**: rings, delay lines and scratch buffers are
  preallocated in `prepareToPlay`; ONNX Runtime runs only on the worker (live) or render thread
  (Studio/Deep); captures are allocated when you press Capture, on the message thread.

## VocalChain (48 kHz, fixed latency)
1. **De-Clipping** - plateau + slope-discontinuity detection, LSAR interpolation (banded Cholesky),
   sign/magnitude constraints; lookahead 128 samples live / 2048 offline.
2. **DeepFilterNet3** streaming ONNX (torchDF export, 512-sample hop, latency measured in CI and
   stored in the manifest). Noise Removal mixes back `(1-x)^2` of the input; Breath Preservation
   caps suppression at about -6 dB on detected breaths.
3. **AI Reconstruction** - REVOICE model (Live/Studio, once trained) or the Deep Restore result.
4. **Artifact detector** (per block, two instances) - non-finite output, vocal loss on strong
   voiced frames, pitch drift > 60 cents for 2 blocks, added energy > +4 dB. Fallback ramps toward
   the conservative path (DFN path, then the declipped input) and recovers over 200 ms.
5. **Spectral stage** (one STFT: 512/128 live, 2048/256 offline) - De-Reverb, De-Harsh, Vocal Detail,
   Harmonic Recovery, Voice-Identity guard. With a Reference Match profile loaded, the Vocal Detail
   target is blended toward the reference's third-octave curve (voice-aware below 400 Hz using the
   tracked f0 of the take vs the reference's median f0) and the de-esser threshold becomes the
   reference's 95th-percentile sibilance ratio - 1 dB. The profile (`ReferenceProfile`, measurements
   only) is immutable and shared by raw pointer; the processor keeps every loaded profile alive, so
   the audio/worker threads never free one.
6. **Microphone profile** - minimum-phase FIR.

Latency of the chain is constant regardless of which models loaded, so PDC never changes when a
model fails or is installed later (it changes only after a restart with a new model kind).

## Offline (Studio / Deep Restore)
Capture stores the raw input (pre-gain) untouched. Reconstruct renders on a background thread with
the offline chain configuration, compensates every latency and returns a buffer with exactly the
capture's length and alignment. Preview plays it in sync with the host transport (or free-running),
level-matched A/B uses BS.1770 integrated loudness.

When Vocal Detail or Reference Match is on, the render is two-pass: the first pass runs the chain
over the whole take and accumulates the long-term spectrum (power average over active frames), the
mean voiced f0 and the harshness balance; the chain is reset and the second pass is seeded with these
and holds them fixed (a static whole-take EQ, as a mix engineer would set it). After the Leveler,
Reference Match runs `matchDynamicsOffline`: slow (50th-pct threshold, up to 3:1, 15/250 ms) and fast
(75th-pct, up to 4:1, 3/70 ms) look-ahead RMS compressors, bisected so the crest factor lands on the
reference's, then a 4x-oversampled true-peak limiter whose ceiling may drop (at most 6 dB) to shave
any remaining excess. Export writes 32-bit float WAV with a BWF time
reference (and optionally the untouched original next to it).

Deep Restore sends a 48 kHz copy (declipped) to the local Python engine (ClearerVoice-Studio,
PyTorch CUDA), which gates each stage on pitch/timbre/level/alignment; the plugin re-checks the
alignment (cross-correlation) and runs its own artifact detector and identity guard on the result.

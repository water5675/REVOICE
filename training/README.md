# REVOICE custom model training

Trains **RevoiceNet**, a causal band-split recurrent network (~1 M parameters) that maps degraded
musical vocals to clean ones in the STFT domain the plugin uses (48 kHz, 1024/256, sqrt-Hann). It
predicts a bounded complex ratio mask (so the singer's own harmonics, phase and timing are kept)
plus a small gated residual (to regenerate bandwidth and clipped energy). Causal in time, so the
same ONNX graph runs live (frame by frame with explicit state) and offline.

## Data you need
* **Clean musical vocals** (required): dry or intentionally processed vocal stems - rap, singing,
  melodic rap, harmonies, ad-libs. Intentional effects in these stems are learned as things to
  keep. Use material you have the rights to; check dataset licences (many singing corpora are
  research/non-commercial only - the licence of your model follows from your data).
* Noise recordings (optional, recommended): room tone, fans, street, hum, keyboard...
* Room impulse responses (optional): measured or simulated RIRs.
Without noise/RIR folders, synthetic noise and RIRs are generated.

## Pipeline
```
pip install -r requirements.txt        # torch with CUDA from pytorch.org for GPU training
cd training
python -m revoice_train.train    --clean D:/vocals/clean --noise D:/noise --rir D:/rirs --out runs/v1
python -m revoice_train.validate --ckpt runs/v1/best.pt --clean D:/vocals/clean --noise D:/noise --rir D:/rirs
python -m revoice_train.export_onnx --ckpt runs/v1/best.pt --models-dir "%APPDATA%/REVOICE/models"
```
Restart the plugin: the AI Reconstruction control becomes available in Live and Studio.

## Degradation model (`degrade.py`)
Random cheap-mic EQ, low-cut / proximity bump, HF roll-off, room reverb (T60 0.15-1.2 s),
noise at -2..30 dB SNR, AGC pumping, bandwidth limiting (8-32 kHz resampling), hard/soft clipping,
random level. Degraded input and target share the same final gain.

## Losses (`losses.py`)
multi-resolution STFT (3 resolutions), waveform L1, compressed complex spectrum, **pitch
preservation** (normalised autocorrelation over the 60-1000 Hz lag range on voiced frames) and
**voice identity** (cepstral envelope distance, or frozen ECAPA speaker embedding with
`identity_model: ecapa`).

## Validation gate (`validate.py`)
On held-out files: SI-SDR gain >= 2 dB, median f0 error <= 15 cents and not worse than the input
by > 5 cents, gross pitch errors not up by > 2 %, timbre (cepstral) distance must improve, voicing
recall >= 0.9. `export_onnx.py` additionally checks that ONNX Runtime frame-by-frame streaming
matches PyTorch full-sequence output (< 1e-3 relative). Only then is the manifest marked
`"validated": true`; the plugin ignores anything else.

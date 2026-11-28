# Microphone profiles

The built-in profiles are **character approximations of microphone classes**, expressed as target
frequency-response curves and realised as minimum-phase FIR filters (no added latency). They are
**not** emulations of any specific microphone model, are not derived from measurements of a
particular unit, and do not model polar pattern, proximity behaviour at different distances,
transient response or noise. They are applied *after* restoration, so they colour the restored
vocal - they do not "undo" the microphone you recorded with.

| Profile | Curve (dB relative to 1 kHz) | Rationale (typical published traits of the class) |
|---|---|---|
| Transparent | flat (bypass) | no coloration |
| Modern Condenser | -3 @20 Hz, -0.5 @40, 0 @80-1k, +1 @3k, +2.5 @5k, +3 @8k, +2.5 @10-12k, +1.5 @16k, -1 @20k | broad presence/air rise of modern large-diaphragm condensers |
| Warm Tube | -1 @20, +1 @100, +1.5 @200, +0.5 @500, 0 @1-3k, -0.5 @6k, -1.5 @10k, -3 @15k, -5 @20k, plus gentle 2nd-harmonic saturation | low-mid weight, soft top, mild even-order harmonics |
| Vintage Studio | -2 @20, +1 @80, +2 @150, +1 @300, 0 @1k, +1 @2-3.5k, 0 @6k, -2 @9k, -4 @12k, -7 @16k, -10 @20k | older studio LDC/ribbon tonal balance: rolled-off highs, proximity warmth |
| Broadcast Dynamic | -8 @20, -3 @50, 0 @100, +1.5 @200, +0.5 @400, 0 @1k, +1 @2.5k, +3 @4k, +3.5 @6k, +1 @8k, -2 @10k, -7 @14k, -14 @20k | end-address broadcast dynamics: LF roll-off, presence peak, early HF roll-off |

The exact points are in `src/dsp/MicProfiles.cpp` (`builtinMicCurve`).

## Using a measured / documented curve

Choose **Custom (measured CSV)** and load a text file with `frequency_hz, gain_db` per line
(comments with `#`, header lines are skipped). The curve is normalised to 0 dB at 1 kHz,
interpolated on a log-frequency axis and turned into a 1024-tap minimum-phase FIR at 48 kHz.
Good sources: your own measurement of your microphone (e.g. against a reference mic), or a
frequency-response chart from the manufacturer's datasheet digitised to CSV. The curve is stored
with the plugin state / presets.

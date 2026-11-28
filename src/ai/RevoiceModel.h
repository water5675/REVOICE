#pragma once
#include "DeepFilterStream.h"
#include "../dsp/Stft.h"

namespace revoice
{
/**
    Runtime for the custom REVOICE musical-vocal reconstruction model (trained with training/).
    ONNX contract (written by training/revoice_train/export_onnx.py):
        spec  [1, 2, T, F]  real/imag STFT (sqrt-Hann, n_fft, hop from manifest), T = 1 per call
        h_in  [...]         recurrent state           -> spec_out [1, 2, T, F], h_out [...]
    The model is causal, so the same graph serves live and offline use.
    Latency = n_fft - hop (STFT) samples.  Only manifests with "validated": true are loaded.
*/
class RevoiceModel
{
public:
    bool init (bool preferGpu, juce::String& status);
    bool isReady() const noexcept { return ready; }
    int getLatency() const noexcept { return ready ? syn.getLatency() : 0; }
    int getHop() const noexcept { return hop; }
    void reset() noexcept;
    /** n must be a multiple of getHop(). Returns false on inference failure (output = silence). */
    bool process (const float* in, float* out, int n) noexcept;
    static bool peekConfig (int& fftSize, int& hop);
private:
    StatefulOnnxStream stream;
    StftAnalyzer ana; StftSynthesizer syn;
    std::vector<cfloat> spec; std::vector<float> packedIn, packedOut;
    int hop = 256, bins = 513;
    bool ready = false;
};
} // namespace revoice

#pragma once
#include "Common.h"
#include <juce_dsp/juce_dsp.h>
#include <memory>

namespace revoice
{
using cfloat = std::complex<float>;

/**
    Streaming STFT analysis/synthesis pair (sqrt-Hann analysis and synthesis windows, arbitrary hop).
    Exact reconstruction is guaranteed for any hop dividing... actually any hop < N, because the
    overlap-add is normalised per position modulo the hop.

    Latency: a sample pushed into analyse() is returned by synthesise() exactly (N - R) samples later.
*/
class StftAnalyzer
{
public:
    void prepare (int fftOrder, int hopSize);
    void reset();
    /** push R new samples, produce N/2+1 bins of the newest N-sample frame. */
    void analyse (const float* hopIn, cfloat* spectrum) noexcept;
    int getFftSize() const noexcept { return N; }
    int getHop() const noexcept { return R; }
    int getNumBins() const noexcept { return N / 2 + 1; }
    const std::vector<float>& getWindow() const noexcept { return window; }
private:
    std::unique_ptr<juce::dsp::FFT> fft;
    int N = 512, R = 128;
    std::vector<float> frame, window, work;
};

class StftSynthesizer
{
public:
    void prepare (int fftOrder, int hopSize);
    void reset();
    void synthesise (const cfloat* spectrum, float* hopOut) noexcept;
    int getLatency() const noexcept { return N - R; }
private:
    std::unique_ptr<juce::dsp::FFT> fft;
    int N = 512, R = 128;
    float inverseScale = 1.0f;
    std::vector<float> window, accum, norm, work;
};

std::vector<float> makeSqrtHann (int N);
} // namespace revoice

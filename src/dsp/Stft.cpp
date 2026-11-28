#include "Stft.h"

namespace revoice
{
std::vector<float> makeSqrtHann (int N)
{
    std::vector<float> w ((size_t) N);
    for (int n = 0; n < N; ++n)
        w[(size_t) n] = std::sqrt (0.5f - 0.5f * std::cos (2.0f * kPi * (float) n / (float) N));
    return w;
}

void StftAnalyzer::prepare (int fftOrder, int hopSize)
{
    fft = std::make_unique<juce::dsp::FFT> (fftOrder);
    N = 1 << fftOrder;
    R = hopSize;
    jassert (R > 0 && R <= N);
    window = makeSqrtHann (N);
    frame.assign ((size_t) N, 0.0f);
    work.assign ((size_t) N * 2, 0.0f);
}

void StftAnalyzer::reset() { std::fill (frame.begin(), frame.end(), 0.0f); }

void StftAnalyzer::analyse (const float* hopIn, cfloat* spectrum) noexcept
{
    std::copy (frame.begin() + R, frame.end(), frame.begin());
    std::copy (hopIn, hopIn + R, frame.end() - R);
    for (int n = 0; n < N; ++n) work[(size_t) n] = frame[(size_t) n] * window[(size_t) n];
    std::fill (work.begin() + N, work.end(), 0.0f);
    fft->performRealOnlyForwardTransform (work.data(), true);
    const int B = N / 2 + 1;
    for (int k = 0; k < B; ++k)
        spectrum[k] = cfloat (work[(size_t) (2 * k)], work[(size_t) (2 * k + 1)]);
}

void StftSynthesizer::prepare (int fftOrder, int hopSize)
{
    fft = std::make_unique<juce::dsp::FFT> (fftOrder);
    N = 1 << fftOrder;
    R = hopSize;
    window = makeSqrtHann (N);
    accum.assign ((size_t) N, 0.0f);
    work.assign ((size_t) N * 2, 0.0f);

    // per-position normalisation of the analysis*synthesis window overlap-add
    norm.assign ((size_t) R, 0.0f);
    for (int n = 0; n < R; ++n)
    {
        double s = 0.0;
        for (int p = n; p < N; p += R) s += (double) window[(size_t) p] * window[(size_t) p];
        norm[(size_t) n] = s > 1e-9 ? (float) (1.0 / s) : 0.0f;
    }

    // calibrate the inverse transform scaling (differs between FFT back-ends)
    std::vector<float> t ((size_t) N * 2, 0.0f);
    t[0] = 1.0f;                                   // DC = 1  -> time domain constant
    fft->performRealOnlyInverseTransform (t.data());
    inverseScale = std::abs (t[0]) > 1e-12f ? (1.0f / (float) N) / t[0] : 1.0f;
}

void StftSynthesizer::reset() { std::fill (accum.begin(), accum.end(), 0.0f); }

void StftSynthesizer::synthesise (const cfloat* spectrum, float* hopOut) noexcept
{
    const int B = N / 2 + 1;
    std::fill (work.begin(), work.end(), 0.0f);
    for (int k = 0; k < B; ++k)
    {
        work[(size_t) (2 * k)]     = spectrum[k].real();
        work[(size_t) (2 * k + 1)] = (k == 0 || k == B - 1) ? 0.0f : spectrum[k].imag();
    }
    fft->performRealOnlyInverseTransform (work.data());
    for (int n = 0; n < N; ++n)
        accum[(size_t) n] += work[(size_t) n] * inverseScale * window[(size_t) n];

    for (int n = 0; n < R; ++n) hopOut[n] = accum[(size_t) n] * norm[(size_t) n];
    std::copy (accum.begin() + R, accum.end(), accum.begin());
    std::fill (accum.end() - R, accum.end(), 0.0f);
}
} // namespace revoice

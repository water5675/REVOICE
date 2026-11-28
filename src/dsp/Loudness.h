#pragma once
#include "PitchTracker.h"

namespace revoice
{
/** ITU-R BS.1770 style K-weighting (RBJ approximation of the two pre-filters). */
struct KWeighting
{
    Biquad shelf, hp;
    void prepare (double fs) { shelf = Biquad::highShelf (fs, 1681.97, 0.7072, 3.99984); hp = Biquad::highpass (fs, 38.1355, 0.5003); }
    void reset() { shelf.reset(); hp.reset(); }
    float process (float x) noexcept { return hp.process (shelf.process (x)); }
};

/** Running (exponential, ~3 s) K-weighted loudness for live level matching. Audio-thread safe. */
class RunningLoudness
{
public:
    void prepare (double fs, int numChannels, float seconds = 3.0f);
    void reset();
    void process (const float* const* ch, int numChannels, int n) noexcept;
    float getLufs() const noexcept;   // approximately LUFS (ungated)
private:
    std::vector<KWeighting> k;
    double ms = 0.0, coeff = 0.0;
};

/** Gated integrated loudness (BS.1770-4: 400 ms blocks, 75 % overlap, -70 LUFS and -10 LU gates). */
float integratedLoudness (const float* const* ch, int numChannels, int numSamples, double fs);
} // namespace revoice

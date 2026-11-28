#pragma once
#include "Common.h"
#include <juce_core/juce_core.h>

namespace revoice
{
struct Biquad
{
    float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0;
    float process (float x) noexcept
    {
        const float y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
    void reset() noexcept { z1 = z2 = 0; }
    // RBJ cookbook designs
    static Biquad lowpass (double fs, double f, double q);
    static Biquad highpass (double fs, double f, double q);
    static Biquad peaking (double fs, double f, double q, double gainDb);
    static Biquad highShelf (double fs, double f, double q, double gainDb);
    static Biquad lowShelf (double fs, double f, double q, double gainDb);
};

/** YIN fundamental-frequency tracker operating on a 12 kHz decimated copy of a 48 kHz stream. */
class PitchTracker
{
public:
    struct Result { float f0 = 0.0f; float aperiodicity = 1.0f; bool voiced = false; };

    void prepare (float minHz = 60.0f, float maxHz = 1100.0f);
    void reset();
    void push (const float* x48, int n) noexcept;
    Result analyse() noexcept;

private:
    static constexpr int kDecim = 4;
    static constexpr int kRate = kInternalRate / kDecim;
    Biquad lp1, lp2;
    int phase = 0;
    int W = 384, tauMin = 11, tauMax = 200;
    std::vector<float> hist;  // decimated history (linear, newest at end)
    std::vector<float> d, cm;
};

/** Cents distance between two frequencies (absolute). */
inline float centsBetween (float a, float b) noexcept
{
    if (a <= 0.0f || b <= 0.0f) return 0.0f;
    return std::abs (1200.0f * std::log2 (a / b));
}
} // namespace revoice

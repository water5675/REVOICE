#pragma once
#include "Common.h"

namespace revoice
{
/**
    Streaming rational polyphase resampler (Kaiser-windowed sinc prototype).

    Conceptually the input is zero-stuffed by L to the "high rate" fsIn*L, filtered by an odd-length
    linear-phase FIR (optionally preceded by `extraDelayHigh` zero taps, i.e. a pure delay at the
    high rate), and decimated by M.  The total delay at the high rate is therefore an exact integer:
        delayHigh = (K0 - 1) / 2 + extraDelayHigh
    which RoundTrip uses to make host -> 48k -> host conversions sample-exact.
*/
class PolyphaseResampler
{
public:
    void prepare (int fsIn, int fsOut, int tapsPerPhase, float cutoffFraction, int extraDelayHigh, int maxInputBlock);
    void reset();

    /** Returns number of output samples written (<= maxOut). */
    int process (const float* in, int nIn, float* out, int maxOut) noexcept;

    int getL() const noexcept { return L; }
    int getM() const noexcept { return M; }
    int64_t getHighRate() const noexcept { return (int64_t) fsIn * L; }
    int64_t getDelayHigh() const noexcept { return delayHigh; }
    int maxOutputFor (int nIn) const noexcept { return (int) (((int64_t) nIn * L) / M) + 2; }
    bool isBypass() const noexcept { return L == 1 && M == 1; }

    static int gcd (int a, int b) { while (b) { int t = a % b; a = b; b = t; } return a; }

private:
    int fsIn = 48000, fsOut = 48000, L = 1, M = 1;
    int K = 1;                       // total prototype length incl. leading zeros
    int J = 1;                       // max taps per phase
    int64_t delayHigh = 0;
    std::vector<float> phaseTaps;    // [L][J], tap j of phase p multiplies x[base - j]
    std::vector<float> ring;         // input history
    int ringMask = 0;
    int64_t inCount = 0;             // number of inputs received (relative, rebased)
    int64_t outPhaseNum = 0;         // m*M accumulator (relative, rebased)
};
/** Whole-buffer, delay-compensated conversion (used when importing audio files). */
std::vector<float> resampleOffline (const float* in, int n, int fsIn, int fsOut);
} // namespace revoice

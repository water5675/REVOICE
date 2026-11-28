#pragma once
#include "Common.h"
#include <juce_core/juce_core.h>

namespace revoice
{
/**
    Clipping detector + least-squares autoregressive (LSAR) interpolator.

    Detection: runs of >= minRun consecutive samples that sit on a flat plateau near the running
    peak level (digital / converter clipping).  Repair: the clipped samples are treated as missing
    and re-estimated by minimising the AR(p) prediction error over the surrounding context
    (Janssen/Veldhuis/Godsill style LSAR), with the constraint that a repaired sample keeps its sign
    and is never smaller in magnitude than the clipped value.

    Streaming with a fixed lookahead: output = input delayed by exactly `lookahead` samples.
*/
class Declipper
{
public:
    struct Config
    {
        int lookahead   = 128;   // samples of right context (== latency)
        int leftContext = 512;
        int arOrder     = 24;
        int maxRun      = 120;   // longer runs are left untouched (conservative)
    };

    void prepare (const Config& c, int maxBlock);
    void reset();
    void setAmount (float amount01) noexcept { amount = clampv (amount01, 0.0f, 1.0f); }
    int getLatency() const noexcept { return cfg.lookahead; }

    /** in/out may alias. */
    void process (const float* in, float* out, int n) noexcept;

    /** Number of clipped runs repaired since prepare (for UI/statistics). */
    int64_t getRepairedRuns() const noexcept { return repairedRuns.load(); }

    /** Offline convenience: repairs a whole buffer in place (zero latency). */
    static void processOffline (float* x, int n, float amount, int64_t* runsOut = nullptr);

private:
    bool isClippedAt (int64_t absIdx, float thr) const noexcept;
    void repairRun (int64_t s, int64_t e, int64_t newest) noexcept;
    float& at (int64_t absIdx) noexcept { return buf[(size_t) (absIdx - base)]; }
    float  at (int64_t absIdx) const noexcept { return buf[(size_t) (absIdx - base)]; }

    Config cfg;
    float amount = 0.0f;
    std::vector<float> buf, orig;      // working (repaired) and original copies
    int64_t base = 0, count = 0;       // abs index of buf[0], number of valid samples
    int64_t finalized = 0, scanPos = 0;
    float peak = 0.0f, peakDecay = 1.0f;
    std::vector<float> peakAt;         // peak-hold level per buffered sample
    // LSAR scratch (preallocated)
    std::vector<double> ac, a, ra, band, rhs, tmp;
    std::atomic<int64_t> repairedRuns { 0 };
};
} // namespace revoice

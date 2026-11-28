#pragma once
#include "PitchTracker.h"

namespace revoice
{
/** Block-level level tracker: block RMS, noise floor (minimum statistics) and active vocal level. */
class LevelTracker
{
public:
    void prepare (int blockSize);
    void reset();
    void update (const float* x, int n, bool voiced) noexcept;
    float rmsDb = -120.0f, floorDb = -90.0f, activeDb = -30.0f;
private:
    MinTracker minT;
    float activeDecayPerBlock = 0.0f;
};

/**
    Breath detector: unvoiced, broadband but not sibilant, above the noise floor yet well below the
    active vocal level.  Output is a smoothed probability used to cap noise suppression on breaths.
*/
class BreathDetector
{
public:
    void prepare (int blockSize);
    void reset();
    float process (const float* ref, int n, const PitchTracker::Result& pitch, const LevelTracker& lv) noexcept;
    float getProbability() const noexcept { return prob; }
private:
    Biquad hp;
    float prob = 0.0f, att = 0.0f, rel = 0.0f;
};

/**
    Conservative artifact detector comparing a neural output with its (declipped, delayed) input.
    Returns a fallback amount in [0,1]: 0 = trust the neural output, 1 = use the conservative path.
*/
class ArtifactDetector
{
public:
    struct Stats { std::atomic<int64_t> nonFinite { 0 }, vocalLoss { 0 }, pitchDrift { 0 }, addedEnergy { 0 }; };

    void prepare (int blockSize);
    void reset();
    float process (const float* ref, const float* neural, int n,
                   const PitchTracker::Result& refPitch, const PitchTracker::Result& outPitch,
                   const LevelTracker& lv) noexcept;
    float getFallback() const noexcept { return fallback; }
    Stats stats;
private:
    float fallback = 0.0f, release = 0.0f;
    int pitchStrikes = 0;
};
} // namespace revoice

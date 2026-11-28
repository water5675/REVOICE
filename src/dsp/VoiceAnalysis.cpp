#include "VoiceAnalysis.h"

namespace revoice
{
// ---------------------------------------------------------------- LevelTracker
void LevelTracker::prepare (int blockSize)
{
    const float blocksPerSec = (float) kInternalRate / (float) blockSize;
    minT.prepare (std::max (1, (int) (blocksPerSec * 0.25f)), 8, -60.0f);   // ~2 s window
    activeDecayPerBlock = 3.0f / blocksPerSec;                                 // 3 dB/s
    reset();
}
void LevelTracker::reset() { rmsDb = -120.0f; floorDb = -90.0f; activeDb = -30.0f; }

void LevelTracker::update (const float* x, int n, bool voiced) noexcept
{
    rmsDb = gainToDb (rms (x, n), -120.0f);
    floorDb = minT.push (rmsDb);
    activeDb -= activeDecayPerBlock;
    if (voiced && rmsDb > activeDb) activeDb = rmsDb;
    activeDb = std::max (activeDb, floorDb + 10.0f);
}

// ---------------------------------------------------------------- BreathDetector
void BreathDetector::prepare (int blockSize)
{
    hp = Biquad::highpass (kInternalRate, 5000.0, 0.707);
    const float rate = (float) kInternalRate / (float) blockSize;
    att = onePoleCoeff (0.02f, rate);
    rel = onePoleCoeff (0.15f, rate);
    reset();
}
void BreathDetector::reset() { hp.reset(); prob = 0.0f; }

float BreathDetector::process (const float* x, int n, const PitchTracker::Result& pitch, const LevelTracker& lv) noexcept
{
    double eAll = 0.0, eHf = 0.0;
    int zc = 0;
    for (int i = 0; i < n; ++i)
    {
        const float h = hp.process (x[i]);
        eAll += (double) x[i] * x[i];
        eHf  += (double) h * h;
        if (i > 0 && ((x[i] >= 0.0f) != (x[i - 1] >= 0.0f))) ++zc;
    }
    const float hfRatio = eAll > 1e-12 ? (float) (eHf / eAll) : 0.0f;
    const float zcr = (float) zc / (float) std::max (1, n);

    const bool raw = ! pitch.voiced
                     && pitch.aperiodicity > 0.35f
                     && lv.rmsDb > lv.floorDb + 6.0f
                     && lv.rmsDb < lv.activeDb - 8.0f
                     && hfRatio < 0.45f              // sibilants are dominated by >5 kHz energy
                     && zcr > 0.02f;
    const float target = raw ? 1.0f : 0.0f;
    const float c = target > prob ? att : rel;
    prob = target + c * (prob - target);
    return prob;
}

// ---------------------------------------------------------------- ArtifactDetector
void ArtifactDetector::prepare (int blockSize)
{
    release = onePoleCoeff (0.20f, (float) kInternalRate / (float) blockSize);
    reset();
}
void ArtifactDetector::reset() { fallback = 0.0f; pitchStrikes = 0; }

float ArtifactDetector::process (const float* ref, const float* neural, int n,
                                 const PitchTracker::Result& rp, const PitchTracker::Result& op,
                                 const LevelTracker& lv) noexcept
{
    float target = 0.0f;
    if (! allFinite (neural, n))
    {
        stats.nonFinite.fetch_add (1, std::memory_order_relaxed);
        target = 1.0f;
    }
    else
    {
        const float refDb = gainToDb (rms (ref, n), -120.0f);
        const float outDb = gainToDb (rms (neural, n), -120.0f);
        const bool strongVoice = rp.voiced && rp.aperiodicity < 0.15f && refDb > lv.floorDb + 15.0f;

        // (a) neural stage removed a clearly voiced, high-SNR vocal frame
        if (strongVoice && outDb < refDb - 20.0f)
        {
            stats.vocalLoss.fetch_add (1, std::memory_order_relaxed);
            target = std::max (target, 0.7f);
        }
        // (b) pitch drift between input and output (persisting for 2 blocks, octave errors excluded)
        if (strongVoice && op.voiced)
        {
            const float c = centsBetween (rp.f0, op.f0);
            const bool octaveErr = std::abs (c - 1200.0f) < 80.0f;
            pitchStrikes = (c > 60.0f && ! octaveErr) ? pitchStrikes + 1 : 0;
            if (pitchStrikes >= 2)
            {
                stats.pitchDrift.fetch_add (1, std::memory_order_relaxed);
                target = std::max (target, 0.6f);
            }
        }
        // (c) output louder than input: energy that was not in the recording (hallucination)
        if (outDb > refDb + 4.0f && outDb > lv.floorDb + 6.0f)
        {
            stats.addedEnergy.fetch_add (1, std::memory_order_relaxed);
            target = std::max (target, 0.8f);
        }
    }
    fallback = target > fallback ? target : target + release * (fallback - target);
    return fallback;
}
} // namespace revoice

#pragma once
#include "Loudness.h"
#include <juce_audio_basics/juce_audio_basics.h>

namespace revoice
{
/**
    Leveler: rides each phrase to the same loudness (so verses, hooks and ad-libs sit at one level),
    then a gentle 3:1 RMS compressor and a -1 dBFS look-ahead peak limiter.

    Amount (0..1) scales the gain-riding range (+/-8 dB at 100 %) and the compression ratio.
    Target phrase loudness is -18 LUFS (a normal vocal-stem level; turn up on the mixer).
*/
constexpr float kLevelerTargetLufs = -18.0f;
constexpr float kLimiterCeilingDb = -1.0f;
constexpr int kLimiterLookahead = 96;        // samples at 48 kHz (2 ms) - part of the chain latency

/** Live (causal) version used at the end of the 48 kHz chain. Latency = kLimiterLookahead. */
class LiveLeveler
{
public:
    void prepare (int blockSize);
    void reset();
    void process (float* x, int n, float amount) noexcept;
    int getLatency() const noexcept { return kLimiterLookahead; }
private:
    KWeighting kw;
    float phraseMs = 0.0f, gainDb = 0.0f, maxLoud = -70.0f, compEnv = 0.0f, rmsAcc = 0.0f, limGain = 1.0f;
    float aPhrase = 0.0f, aGain = 0.0f, aMaxDecay = 0.0f, aAtt = 0.0f, aRel = 0.0f, aRms = 0.0f, aLimRel = 0.0f;
    bool init = false;
    std::vector<float> delay; int dpos = 0;
    std::vector<float> peakWin; // ring of |x| for look-ahead max
};

/** Offline (non-causal, centred windows) version used after Studio / Deep Restore renders. */
void levelOffline (juce::AudioBuffer<float>& buf, double fs, float amount, juce::String* report = nullptr);

/** Peak-to-average ratio of a vocal (99.9th-percentile |x| over the RMS of its active parts), dB. */
float crestFactorDb (const float* x, int n, double fs);

/** Reference Match smoothness (offline): slow + fast RMS compression, only as strong as needed to bring the
    vocal's crest factor down to the reference's (scaled by amount), then normalise to targetLufs
    (NaN = keep the input loudness) and true-peak limit at -1 dBFS. No other processing. */
void matchDynamicsOffline (juce::AudioBuffer<float>& buf, double fs, float amount, float refCrestDb, float targetLufs, juce::String* report = nullptr);
} // namespace revoice

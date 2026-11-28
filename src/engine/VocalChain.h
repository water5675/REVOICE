#pragma once
#include "../dsp/Declipper.h"
#include "../dsp/SpectralVocalProcessor.h"
#include "../dsp/VoiceAnalysis.h"
#include "../dsp/MicProfiles.h"
#include "../dsp/Leveler.h"
#include "../ai/DeepFilterStream.h"
#include "../ai/RevoiceModel.h"

namespace revoice
{
/** User-facing processing amounts (0..1) for one chain. */
struct ChainParams
{
    float aiRecon = 0.7f, noiseRemoval = 0.6f, deReverb = 0.0f, deClip = 0.0f, deHarsh = 0.0f,
          detail = 0.0f, harmonic = 0.0f, identity = 0.7f, breath = 0.6f, leveler = 0.0f;
    int strength = 0;   // Reconstruction Strength: 0 normal, 1 strong, 2 maximum
    int micProfile = 0;
    float refMatch = 0.0f;                        // Reference Match amount (0..1)
    const ReferenceProfile* reference = nullptr;  // kept alive by the owner (never freed while in use)
};

struct ChainConfig
{
    bool offline = false;      // larger STFT / declip context, no latency constraints
    bool preferGpu = false;
    bool loadDfn = true;
    bool loadRevoiceModel = true;
};

struct ChainStatus
{
    std::atomic<bool> dfnReady { false }, reconModelReady { false };
    std::atomic<float> fallback { 0.0f }, breath { 0.0f };
    std::atomic<int64_t> inferenceErrors { 0 };
};

/**
    Mono 48 kHz restoration chain, processed in fixed blocks of getBlockSize() samples:

        in -> Declip -> +--> DeepFilterNet3 (Noise Removal, Breath Preservation) --+
                        +--> REVOICE model / external Deep-Restore result ---------+-> AI Reconstruction mix
                        +--> delayed reference ---------------------------------------> artifact detection / fallback
           -> Spectral stage (De-Reverb, De-Harsh, Vocal Detail, Harmonic Recovery, Identity guard)
           -> Microphone profile -> out

    Output is the input delayed by exactly getLatency() samples.  Not real-time safe: run it on a
    worker thread (live) or an offline render thread.
*/
class VocalChain
{
public:
    /** Loads models and allocates; returns a human-readable status. */
    void prepare (const ChainConfig& cfg, juce::String& status);
    void reset();
    int getBlockSize() const noexcept { return H; }
    int getLatency() const noexcept { return totalLatency; }
    void setParams (const ChainParams& p) noexcept { params = p; }
    MicProfileProcessor& getMic() noexcept { return mic; }

    /** n == getBlockSize(). externalRecon (optional) must be aligned with `in`. */
    void process (const float* in, float* out, int n, const float* externalRecon = nullptr) noexcept;

    const ChainStatus& getStatus() const noexcept { return status; }
    const ArtifactDetector& getRecDetector() const noexcept { return artRec; }
    const ArtifactDetector& getDfnDetector() const noexcept { return artDfn; }
    float getT60() const noexcept { return spectral.getEstimatedT60(); }
    float getCutoffHz() const noexcept { return spectral.getDetectedCutoffHz(); }
    int64_t getDeclippedRuns() const noexcept { return declip.getRepairedRuns(); }
    juce::String debugDetail() const { return spectral.debugDetailCurve(); }
    float getVoiceF0() const noexcept { return spectral.getVoiceF0(); }
    SpectralVocalProcessor::AdaptiveState exportAdaptiveState() const { return spectral.exportAdaptiveState(); }
    void importAdaptiveState (const SpectralVocalProcessor::AdaptiveState& s, bool freeze) { spectral.importAdaptiveState (s, freeze); }

    /** Latency the chain *will* have, computed from manifests without loading models. */
    static int predictLatency (bool offline);
    static int predictBlockSize();

private:
    ChainConfig cfg;
    ChainParams params;
    ChainStatus status;
    int H = 512, totalLatency = 0, ND = 0;
    Declipper declip;
    DeepFilterStream dfn;
    RevoiceModel recon;
    DelayLine refDelay, dfnPad, recPad, extDelay;
    PitchTracker pitchRef, pitchDfn, pitchRec;
    LevelTracker level;
    BreathDetector breath;
    ArtifactDetector artDfn, artRec;
    SpectralVocalProcessor spectral;
    MicProfileProcessor mic;
    LiveLeveler leveler;
    // subtle "air" exciter for Vocal Detail: harmonics of 2.5-7 kHz content placed above 7 kHz
    Biquad exHp1, exHp2, exLp1, exLp2, exOut1, exOut2;
    float exMidMs = 0.0f, exGenMs = 0.0f, aEx = 0.0f;
    std::vector<float> xd, ref, xn, xr, xe, yDfn, y, ys;
};
} // namespace revoice

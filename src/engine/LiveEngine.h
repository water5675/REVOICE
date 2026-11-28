#pragma once
#include "VocalChain.h"
#include "RoundTrip.h"
#include <juce_core/juce_core.h>

namespace revoice
{
/** Lock-free parameter snapshot shared between UI/audio thread and the worker. */
struct AtomicChainParams
{
    std::atomic<float> aiRecon { 0.7f }, noiseRemoval { 0.6f }, deReverb { 0 }, deClip { 0 }, deHarsh { 0 },
                       detail { 0 }, harmonic { 0 }, identity { 0.7f }, breath { 0.6f }, leveler { 0 }, refMatch { 0 };
    std::atomic<int> micProfile { 0 }, strength { 0 };
    std::atomic<const ReferenceProfile*> reference { nullptr };
    void store (const ChainParams& p) noexcept
    {
        aiRecon = p.aiRecon; noiseRemoval = p.noiseRemoval; deReverb = p.deReverb; deClip = p.deClip; deHarsh = p.deHarsh;
        detail = p.detail; harmonic = p.harmonic; identity = p.identity; breath = p.breath; leveler = p.leveler; micProfile = p.micProfile; strength = p.strength;
        refMatch = p.refMatch; reference = p.reference;
    }
    ChainParams load() const noexcept
    {
        ChainParams p;
        p.aiRecon = aiRecon; p.noiseRemoval = noiseRemoval; p.deReverb = deReverb; p.deClip = deClip; p.deHarsh = deHarsh;
        p.detail = detail; p.harmonic = harmonic; p.identity = identity; p.breath = breath; p.leveler = leveler; p.micProfile = micProfile; p.strength = strength;
        p.refMatch = refMatch; p.reference = reference.load();
        return p;
    }
};

/**
    Real-time bridge.  The audio thread only copies samples into / out of preallocated rings indexed
    by absolute input-sample time; all neural inference and spectral DSP run on a background worker
    thread.  A processed sample for input time s is played at time s + latency.  If the worker has not
    delivered it in time, the (identically delayed) dry signal is used instead, so timing never drifts.
*/
class LiveEngine : private juce::Thread
{
public:
    LiveEngine();
    ~LiveEngine() override;

    /** Message/setup thread. Allocates everything; models load on the worker in the background. */
    void prepare (double sampleRate, int maxBlock, int numChannels, bool preferGpu);
    void release();

    int getLatencySamples() const noexcept { return reportedLatency; }
    AtomicChainParams& params() noexcept { return sharedParams; }

    // ---- audio thread (wait-free unless nonRealtime == true)
    void pushInput (const float* const* in, int numChannels, int n) noexcept;
    /** Writes processed audio for the block just pushed. `dry` = input delayed by getLatencySamples().
        Returns fraction of samples that came from the worker (1 = fully processed). */
    float pullOutput (float* const* out, const float* const* dry, int numChannels, int n, bool nonRealtime) noexcept;
    void resetTimeline() noexcept;   // call after a transport jump / prepare

    // ---- status (any thread)
    juce::String getStatusText() const;
    bool isModelReady() const noexcept;
    bool isReconModelReady() const noexcept;
    float getFallback() const noexcept;
    float getBreath() const noexcept;
    int64_t getArtifactEvents() const noexcept;
    int64_t getUnderruns() const noexcept { return underruns.load(); }
    MicProfileProcessor* getMic (int ch) noexcept { return ch < (int) chains.size() ? &chains[(size_t) ch]->getMic() : nullptr; }
    void setMicCustomCurve (const std::vector<CurvePoint>& pts);

private:
    void run() override;
    void workerReset (int64_t fromIndex);

    AtomicChainParams sharedParams;
    int fs = 48000, numCh = 1, maxBlock = 512, reportedLatency = 0, rtLatency = 0;
    bool gpu = false;
    std::vector<std::unique_ptr<VocalChain>> chains;
    std::vector<RoundTrip> trips;

    // rings (per channel), absolute indexing
    int ringSize = 0, ringMask = 0;
    std::vector<std::vector<float>> inRing, outRing;
    std::atomic<int64_t> inWritten { 0 }, outWritten { 0 }, outValidFrom { 0 };
    std::atomic<int64_t> timelineEpoch { 0 };
    int64_t audioPos = 0;          // audio thread: absolute index of next input sample
    std::atomic<int64_t> resetRequest { -1 };

    // worker scratch
    int64_t readPos = 0, workerBase = 0, producedHost = 0;
    std::vector<std::vector<float>> scratchHost, scratch48, fifo48, block48, out48, hostOut;
    std::vector<int> fifoCount;

    juce::WaitableEvent outputEvent;
    std::atomic<int64_t> underruns { 0 };
    std::atomic<bool> chainsReady { false };
    mutable std::mutex statusLock; juce::String statusText;
    std::vector<CurvePoint> pendingCustom; std::atomic<bool> customPending { false }; std::mutex customLock;
};
} // namespace revoice

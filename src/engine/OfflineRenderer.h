#pragma once
#include "VocalChain.h"
#include "RoundTrip.h"
#include "DeepRestoreClient.h"
#include <juce_audio_basics/juce_audio_basics.h>

namespace revoice
{
enum class OfflineMode { Studio, DeepRestore };

struct OfflineJob
{
    juce::AudioBuffer<float> input;   // original capture (never modified)
    double sampleRate = 48000.0;
    ChainParams params;
    float inputGainDb = 0.0f;
    OfflineMode mode = OfflineMode::Studio;
    bool preferGpu = false;
    std::vector<CurvePoint> customCurve;
    DeepRestoreClient::Options deep;
    std::shared_ptr<const ReferenceProfile> reference;   // Reference Match (optional), kept alive for the render
};

/**
    Background renderer for Studio and Deep Restore modes.  Produces a processed buffer with exactly
    the same length and sample alignment as the capture (all latencies compensated).
*/
class OfflineRenderer : private juce::Thread
{
public:
    enum class State { Idle, Running, Done, Failed };
    OfflineRenderer();
    ~OfflineRenderer() override;

    bool start (OfflineJob&& job);     // message thread
    void cancel();
    State getState() const noexcept { return state.load(); }
    float getProgress() const noexcept { return progress.load(); }
    juce::String getMessage() const { std::lock_guard<std::mutex> l (lock); return message; }
    juce::String getReport() const { std::lock_guard<std::mutex> l (lock); return report; }
    /** Valid when state == Done. Ownership stays here until the next start(). */
    const juce::AudioBuffer<float>& getResult() const noexcept { return result; }

    /** Synchronous render (used by the CLI and tests). */
    static bool render (const OfflineJob& job, juce::AudioBuffer<float>& out, juce::String& report,
                        std::function<bool (float, const juce::String&)> progressFn);

    /** Lag (samples) of b relative to a, searched within +/- maxLag (FFT cross-correlation). */
    static int estimateLag (const float* a, const float* b, int n, int maxLag);

private:
    void run() override;
    void setMessage (const juce::String& m) { std::lock_guard<std::mutex> l (lock); message = m; }
    OfflineJob job;
    juce::AudioBuffer<float> result;
    std::atomic<State> state { State::Idle };
    std::atomic<float> progress { 0.0f };
    mutable std::mutex lock;
    juce::String message, report;
};
} // namespace revoice

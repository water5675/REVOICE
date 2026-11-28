#pragma once
#include "ModelManager.h"

namespace revoice
{
/**
    Generic runner for frame-streaming ONNX models whose recurrent / buffer state is passed explicitly
    (e.g. the torchDF export of DeepFilterNet3: input_frame[hop] + 12 state tensors -> enhanced frame +
    new_* states).  State tensors are double-buffered and bound with IoBinding, so a hop costs one
    Run() with no allocations.

    Thread model: one instance per audio channel, used only from a single worker thread.
*/
class StatefulOnnxStream
{
public:
    StatefulOnnxStream();
    ~StatefulOnnxStream();

    /** Loads the session (shared) and allocates buffers. Not real-time safe. */
    bool init (const ModelEntry& e, bool preferGpu, juce::String& err);
    bool isReady() const noexcept { return ready; }
    void resetState() noexcept;
    int getHop() const noexcept { return hop; }
    juce::String getProvider() const { return provider; }

    /** Processes exactly getHop() samples. Returns false on inference failure. */
    bool processHop (const float* in, float* out) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    bool ready = false;
    int hop = 0;
    juce::String provider;
};

/** DeepFilterNet3 streaming denoiser with a fixed, manifest-declared latency. */
class DeepFilterStream
{
public:
    bool init (bool preferGpu, juce::String& status);
    bool isReady() const noexcept { return stream.isReady(); }
    /** samples; total delay of processHop() output relative to its input. */
    int getLatency() const noexcept { return latency; }
    int getHop() const noexcept { return hop; }
    void reset() noexcept { stream.resetState(); }
    bool processHop (const float* in, float* out) noexcept { return stream.processHop (in, out); }
    juce::String getProvider() const { return stream.getProvider(); }

    /** Reads hop/latency from the manifest without loading the session (cheap, any thread but audio). */
    static bool peekConfig (int& hopOut, int& latencyOut);
private:
    StatefulOnnxStream stream;
    int hop = 0, latency = 0;
};
} // namespace revoice

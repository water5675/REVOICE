#pragma once
#include <juce_audio_formats/juce_audio_formats.h>
#include <functional>

namespace revoice
{
/**
    Client for the local Python "Deep Restore" engine (engine_py/), which runs ClearerVoice-Studio
    (MossFormer2_SE_48K + MossFormer2_SR_48K) and, optionally, a generative restorer with PyTorch on
    CUDA (CPU fallback).  Communication is file-based (job folder with WAV + JSON), the engine never
    touches the original recording, and the plugin re-checks alignment and artifacts on the result.
*/
class DeepRestoreClient
{
public:
    struct Options
    {
        bool superResolution = true;      // MossFormer2_SR_48K after enhancement
        bool generative = false;          // opt-in generative stage (see docs/GENERATIVE_EVAL.md)
        juce::String device = "auto";     // auto | cuda | cpu
        int strength = 0;                 // 0 normal, 1 strong (2 enhancement passes), 2 maximum (+ generative)
    };

    /** Python interpreter that has the engine requirements installed (or empty). */
    static juce::File findPython();
    static juce::File findEngineScript();
    static bool isAvailable (juce::String& why);

    /** Blocking; call from a background thread. input/output are 48 kHz buffers of equal length. */
    static bool run (const juce::AudioBuffer<float>& input48, juce::AudioBuffer<float>& output48,
                     const Options& opts, std::function<bool (float, const juce::String&)> progress,
                     juce::String& report, juce::String& error);
};
} // namespace revoice

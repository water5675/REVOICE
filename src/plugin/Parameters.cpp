#include "Parameters.h"
#include "../dsp/MicProfiles.h"

namespace revoice::pid
{
juce::AudioProcessorValueTreeState::ParameterLayout createLayout()
{
    using namespace juce;
    AudioProcessorValueTreeState::ParameterLayout l;
    auto pct = [&] (const char* id, const char* name, float def)
    {
        l.add (std::make_unique<AudioParameterFloat> (ParameterID { id, 1 }, name, NormalisableRange<float> (0.0f, 100.0f, 0.1f), def,
                                                      AudioParameterFloatAttributes().withLabel ("%")));
    };
    pct (aiRecon,  "AI Reconstruction", 70.0f);
    pct (noise,    "Noise Removal", 60.0f);
    pct (deReverb, "De-Reverb", 0.0f);
    pct (deClip,   "De-Clipping", 0.0f);
    pct (deHarsh,  "De-Harsh", 0.0f);
    pct (detail,   "Vocal Detail", 0.0f);
    pct (harmonic, "Harmonic Recovery", 0.0f);
    pct (identity, "Voice Identity Preservation", 70.0f);
    pct (breath,   "Breath Preservation", 60.0f);
    pct (leveler,  "Leveler", 0.0f);
    pct (refMatch, "Reference Match", 0.0f);
    l.add (std::make_unique<AudioParameterChoice> (ParameterID { strength, 1 }, "Reconstruction Strength", StringArray { "Normal", "Strong", "Maximum" }, 0));
    l.add (std::make_unique<AudioParameterChoice> (ParameterID { mic, 1 }, "Microphone Profile", revoice::micProfileNames(), 0));
    pct (dryWet,   "Dry/Wet", 100.0f);
    l.add (std::make_unique<AudioParameterFloat> (ParameterID { inGain, 1 }, "Input Gain", NormalisableRange<float> (-24.0f, 24.0f, 0.1f), 0.0f,
                                                  AudioParameterFloatAttributes().withLabel ("dB")));
    l.add (std::make_unique<AudioParameterFloat> (ParameterID { outGain, 1 }, "Output Gain", NormalisableRange<float> (-24.0f, 24.0f, 0.1f), 0.0f,
                                                  AudioParameterFloatAttributes().withLabel ("dB")));
    l.add (std::make_unique<AudioParameterChoice> (ParameterID { mode, 1 }, "Mode", StringArray { "Live", "Studio", "Deep Restore" }, 0));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { abSelect, 1 }, "A/B (A = original)", false));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { levelMatch, 1 }, "Level-matched A/B", true));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { monitor, 1 }, "Live Monitor While Capturing", true));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { useGpu, 1 }, "Use GPU (CUDA)", false));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { superRes, 1 }, "Deep: Super-Resolution", true));
    l.add (std::make_unique<AudioParameterBool> (ParameterID { generative, 1 }, "Deep: Generative Stage", false));
    return l;
}
} // namespace revoice::pid

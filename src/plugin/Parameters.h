#pragma once
#include <juce_audio_processors/juce_audio_processors.h>

namespace revoice::pid
{
inline constexpr const char* aiRecon      = "aiRecon";
inline constexpr const char* noise        = "noiseRemoval";
inline constexpr const char* deReverb     = "deReverb";
inline constexpr const char* deClip       = "deClip";
inline constexpr const char* deHarsh      = "deHarsh";
inline constexpr const char* detail       = "vocalDetail";
inline constexpr const char* harmonic     = "harmonicRecovery";
inline constexpr const char* identity     = "identity";
inline constexpr const char* breath       = "breath";
inline constexpr const char* leveler      = "leveler";
inline constexpr const char* refMatch     = "referenceMatch";
inline constexpr const char* strength     = "reconStrength";
inline constexpr const char* mic          = "micProfile";
inline constexpr const char* dryWet       = "dryWet";
inline constexpr const char* inGain       = "inputGain";
inline constexpr const char* outGain      = "outputGain";
inline constexpr const char* mode         = "mode";
inline constexpr const char* abSelect     = "abSelect";      // false = B (processed), true = A (original)
inline constexpr const char* levelMatch   = "levelMatch";
inline constexpr const char* monitor      = "liveMonitor";   // Studio/Deep: monitor with live processing while capturing
inline constexpr const char* useGpu       = "useGpu";
inline constexpr const char* superRes     = "deepSuperRes";
inline constexpr const char* generative   = "deepGenerative";

juce::AudioProcessorValueTreeState::ParameterLayout createLayout();
} // namespace revoice::pid

namespace revoice
{
enum class ProcessingMode { Live = 0, Studio = 1, DeepRestore = 2 };
}

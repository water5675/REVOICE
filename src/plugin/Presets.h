#pragma once
#include <juce_audio_processors/juce_audio_processors.h>

namespace revoice
{
struct FactoryPreset { const char* name; std::vector<std::pair<const char*, float>> values; };

const std::vector<FactoryPreset>& factoryPresets();
void applyFactoryPreset (juce::AudioProcessorValueTreeState& apvts, int index);

/** User presets: XML files in %APPDATA%/REVOICE/Presets */
juce::File userPresetFolder();
bool saveUserPreset (juce::AudioProcessorValueTreeState& apvts, const juce::String& name);
bool loadUserPreset (juce::AudioProcessorValueTreeState& apvts, const juce::File& file);
juce::Array<juce::File> listUserPresets();
} // namespace revoice

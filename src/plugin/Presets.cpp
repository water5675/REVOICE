#include "Presets.h"
#include "Parameters.h"
#include "../ai/OrtRuntime.h"

namespace revoice
{
const std::vector<FactoryPreset>& factoryPresets()
{
    using namespace pid;
    // Values are in parameter units (% / dB / choice index). Unlisted parameters reset to defaults.
    static const std::vector<FactoryPreset> p {
        { "Default", {} },
        { "Rap - Close Mic", { { noise, 65 }, { aiRecon, 70 }, { deClip, 40 }, { deHarsh, 35 }, { detail, 30 }, { identity, 80 }, { breath, 50 } } },
        { "Singing - Airy", { { noise, 55 }, { aiRecon, 60 }, { deReverb, 20 }, { deHarsh, 25 }, { detail, 45 }, { harmonic, 40 }, { identity, 75 }, { breath, 80 }, { mic, 1 } } },
        { "Melodic Rap", { { noise, 60 }, { aiRecon, 65 }, { deClip, 30 }, { deHarsh, 30 }, { detail, 35 }, { identity, 80 }, { breath, 60 } } },
        { "Harmonies / Stacks", { { noise, 50 }, { aiRecon, 50 }, { deHarsh, 40 }, { detail, 20 }, { identity, 90 }, { breath, 40 } } },
        { "Ad-libs (keep FX)", { { noise, 40 }, { aiRecon, 40 }, { deClip, 20 }, { identity, 95 }, { breath, 70 }, { dryWet, 85 } } },
        { "Phone Demo Rescue", { { noise, 80 }, { aiRecon, 85 }, { deClip, 60 }, { deReverb, 40 }, { deHarsh, 30 }, { detail, 60 }, { harmonic, 70 }, { identity, 65 }, { mode, 2 } } },
        // Derived from the clover_2026-11-27 Deep Restore take: that output measured very dark (2-4 kHz at -18 dB,
        // 4-8 kHz at -28 dB vs. the mids), boomy (+8.6 dB at 80-250 Hz) and uneven (4.9 dB phrase-to-phrase).
        { "Crisp & Leveled", { { aiRecon, 80 }, { noise, 80 }, { deClip, 50 }, { deHarsh, 35 }, { detail, 100 }, { harmonic, 50 },
                               { identity, 70 }, { breath, 40 }, { leveler, 100 }, { mic, 0 }, { strength, 1 } } },
        { "Max Clean (hard reconstruction)", { { aiRecon, 100 }, { noise, 100 }, { deReverb, 50 }, { deClip, 60 }, { deHarsh, 35 }, { detail, 80 },
                                               { harmonic, 25 }, { identity, 50 }, { breath, 30 }, { leveler, 100 }, { mic, 0 }, { strength, 2 } } },
        { "Untreated Room", { { noise, 60 }, { aiRecon, 60 }, { deReverb, 65 }, { detail, 25 }, { identity, 75 }, { breath, 60 } } },
    };
    return p;
}

void applyFactoryPreset (juce::AudioProcessorValueTreeState& apvts, int index)
{
    const auto& all = factoryPresets();
    if (index < 0 || index >= (int) all.size()) return;
    for (auto* p : apvts.processor.getParameters())
        if (auto* rp = dynamic_cast<juce::RangedAudioParameter*> (p))
        {
            const auto id = rp->getParameterID();
            if (id == pid::mode || id == pid::abSelect || id == pid::useGpu || id == pid::refMatch) continue;  // workflow / reference, not tone
            rp->setValueNotifyingHost (rp->getDefaultValue());
        }
    for (auto& [id, v] : all[(size_t) index].values)
        if (auto* rp = apvts.getParameter (id))
            rp->setValueNotifyingHost (rp->convertTo0to1 (v));
}

juce::File userPresetFolder()
{
    auto d = getUserDataFolder().getChildFile ("Presets");
    d.createDirectory();
    return d;
}

bool saveUserPreset (juce::AudioProcessorValueTreeState& apvts, const juce::String& name)
{
    auto state = apvts.copyState();
    if (auto xml = state.createXml())
        return xml->writeTo (userPresetFolder().getChildFile (juce::File::createLegalFileName (name) + ".revoicepreset"));
    return false;
}

bool loadUserPreset (juce::AudioProcessorValueTreeState& apvts, const juce::File& f)
{
    auto xml = juce::XmlDocument::parse (f);
    if (xml == nullptr || ! xml->hasTagName (apvts.state.getType())) return false;
    auto vt = juce::ValueTree::fromXml (*xml);
    for (auto* p : apvts.processor.getParameters())
        if (auto* rp = dynamic_cast<juce::RangedAudioParameter*> (p))
        {
            if (rp->getParameterID() == pid::abSelect) continue;
            auto child = vt.getChildWithProperty ("id", rp->getParameterID());
            if (child.isValid()) rp->setValueNotifyingHost (rp->convertTo0to1 ((float) child.getProperty ("value")));
        }
    return true;
}

juce::Array<juce::File> listUserPresets()
{
    auto files = userPresetFolder().findChildFiles (juce::File::findFiles, false, "*.revoicepreset");
    files.sort();
    return files;
}
} // namespace revoice

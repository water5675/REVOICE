#pragma once
#include "Common.h"
#include <juce_audio_basics/juce_audio_basics.h>
#include <memory>
#include <array>

namespace revoice
{
/**
    Measurements of a reference vocal (an acapella whose sound you want to match). Only these numbers
    are kept - never the reference audio itself:
      - long-term spectrum in 1/3-octave bands (63 Hz - 16 kHz), relative to the 0.5-2 kHz level
      - which bands carry real content (codec low-pass etc. are ignored)
      - median f0 (so the low end can be matched voice-relatively)
      - sibilance peak level (5-10 kHz vs 1-4 kHz, 95th percentile)
      - peak-to-average ratio ("crest") and integrated loudness
*/
struct ReferenceProfile
{
    static constexpr int kBands = 25;
    static const float* bandCentres();          // 63 ... 16000 Hz
    std::array<float, kBands> curveDb {};       // relative to the 0.5-2 kHz mean
    std::array<bool, kBands> valid {};
    float f0 = 0.0f, sibP95 = 0.0f, crestDb = 12.0f, lufs = -14.0f;
    juce::String name;

    /** Interpolated target (dB, relative to 0.5-2 kHz). Returns false where the reference has no content. */
    bool targetAt (float hz, float& db) const noexcept;

    static std::shared_ptr<const ReferenceProfile> analyse (const juce::AudioBuffer<float>& audio, double fs, const juce::String& name);
    juce::var toVar() const;
    static std::shared_ptr<const ReferenceProfile> fromVar (const juce::var& v);
};
} // namespace revoice

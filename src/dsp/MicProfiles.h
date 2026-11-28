#pragma once
#include "Common.h"
#include <juce_core/juce_core.h>
#include <mutex>

namespace revoice
{
/**
    Microphone character profiles.

    IMPORTANT: the built-in profiles are *character approximations* (target frequency-response
    curves typical of the microphone class, documented in docs/MIC_PROFILES.md).  They are NOT
    emulations of any specific microphone model.  A measured response can be loaded as a CSV
    ("Custom (measured CSV)"): the curve is turned into a minimum-phase FIR, so no latency is added.
*/
enum class MicProfile { Transparent = 0, ModernCondenser, WarmTube, VintageStudio, BroadcastDynamic, CustomCsv, NumProfiles };

struct CurvePoint { float hz, db; };

const juce::StringArray& micProfileNames();
std::vector<CurvePoint> builtinMicCurve (MicProfile p);
/** Parses "freq,dB" lines (comments with #). Returns empty on failure. */
std::vector<CurvePoint> parseResponseCsv (const juce::String& text);
/** Minimum-phase FIR (48 kHz) matching the curve, normalised to 0 dB at 1 kHz. */
std::vector<float> designMinPhaseFir (const std::vector<CurvePoint>& curve, int taps = 1024);

class MicProfileProcessor
{
public:
    void prepare (int maxBlock);
    void reset();
    /** Thread-safe: called from the UI/message thread. */
    void setCustomCurve (const std::vector<CurvePoint>& pts);
    /** Called on the processing (worker/offline) thread at block start. */
    void update (int profileIndex);
    void process (const float* in, float* out, int n) noexcept;
private:
    void runFir (const std::vector<float>& h, std::vector<float>& hist, const float* in, float* out, int n) noexcept;
    int current = -1, pending = 0;
    std::vector<float> irA, irB; bool useA = true; bool crossfade = false;
    std::vector<float> histA, histB, tmpA, tmpB;
    bool saturation = false;
    float dcX = 0.0f, dcY = 0.0f;
    std::mutex customLock; std::vector<CurvePoint> custom; std::atomic<int> customVersion { 0 }; int usedCustomVersion = -1;
};
} // namespace revoice

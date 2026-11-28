#pragma once
#include "../dsp/Resampler.h"
#include <juce_core/juce_core.h>

namespace revoice
{
/**
    host-rate -> 48 kHz -> (chain with integer latency D48) -> host-rate, with a total delay that is an
    exact integer number of host samples.  The up-sampler receives extra high-rate delay taps so that
        delayDown + D48 * highRate/48k + delayUp  ==  k * highRate/fsHost.
    Supports any integer host rate (44.1/48/88.2/96/192 kHz ...).
*/
class RoundTrip
{
public:
    void prepare (int hostRate, int chainLatency48, int maxHostBlock);
    void reset() { down.reset(); up.reset(); }
    int getHostLatency() const noexcept { return hostLatency; }
    bool isBypass() const noexcept { return bypass; }
    int maxInternalFor (int hostSamples) const noexcept { return bypass ? hostSamples : down.maxOutputFor (hostSamples); }
    int maxHostFor (int internalSamples) const noexcept { return bypass ? internalSamples : up.maxOutputFor (internalSamples); }
    int toInternal (const float* in, int n, float* out48, int max48) noexcept;
    int toHost (const float* in48, int n48, float* outHost, int maxHost) noexcept;
private:
    PolyphaseResampler down, up;
    bool bypass = true;
    int hostLatency = 0;
};
} // namespace revoice

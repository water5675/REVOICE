#include "RoundTrip.h"

namespace revoice
{
void RoundTrip::prepare (int fs, int chainLatency48, int maxHostBlock)
{
    bypass = (fs == kInternalRate);
    if (bypass) { hostLatency = chainLatency48; return; }

    constexpr int taps = 64;
    constexpr float cutoff = 0.92f;
    const int maxInternalBlock = (int) ((int64_t) maxHostBlock * kInternalRate / fs) + 16;
    down.prepare (fs, kInternalRate, taps, cutoff, 0, maxHostBlock + 16);
    up.prepare (kInternalRate, fs, taps, cutoff, 0, maxInternalBlock + 16);

    jassert (down.getHighRate() == up.getHighRate());
    const int64_t highPerHost = down.getL();                     // highRate / fs
    const int64_t highPer48   = up.getL();                       // highRate / 48k
    const int64_t total0 = down.getDelayHigh() + (int64_t) chainLatency48 * highPer48 + up.getDelayHigh();
    const int extra = (int) ((highPerHost - (total0 % highPerHost)) % highPerHost);
    if (extra != 0) up.prepare (kInternalRate, fs, taps, cutoff, extra, maxInternalBlock + 16);
    const int64_t total = down.getDelayHigh() + (int64_t) chainLatency48 * highPer48 + up.getDelayHigh();
    jassert (total % highPerHost == 0);
    hostLatency = (int) (total / highPerHost);
}

int RoundTrip::toInternal (const float* in, int n, float* out48, int max48) noexcept
{
    if (bypass) { const int m = std::min (n, max48); std::copy (in, in + m, out48); return m; }
    return down.process (in, n, out48, max48);
}

int RoundTrip::toHost (const float* in48, int n48, float* outHost, int maxHost) noexcept
{
    if (bypass) { const int m = std::min (n48, maxHost); std::copy (in48, in48 + m, outHost); return m; }
    return up.process (in48, n48, outHost, maxHost);
}
} // namespace revoice

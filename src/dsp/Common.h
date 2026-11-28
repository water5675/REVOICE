#pragma once
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <complex>
#include <atomic>

namespace revoice
{
constexpr int kInternalRate = 48000;   // all neural + spectral processing runs at 48 kHz
constexpr float kPi = 3.14159265358979323846f;

inline float dbToGain (float db) noexcept   { return std::pow (10.0f, db * 0.05f); }
inline float gainToDb (float g, float floorDb = -150.0f) noexcept
{
    return g > 1.0e-12f ? std::max (floorDb, 20.0f * std::log10 (g)) : floorDb;
}
inline float powToDb (float p, float floorDb = -150.0f) noexcept
{
    return p > 1.0e-15f ? std::max (floorDb, 10.0f * std::log10 (p)) : floorDb;
}
template <typename T> inline T clampv (T v, T lo, T hi) noexcept { return v < lo ? lo : (v > hi ? hi : v); }
inline float lerpf (float a, float b, float t) noexcept { return a + (b - a) * t; }

/** One-pole smoothing coefficient for a time constant (seconds) at a given update rate (Hz). */
inline float onePoleCoeff (float seconds, float updateRateHz) noexcept
{
    if (seconds <= 0.0f) return 0.0f;
    return std::exp (-1.0f / (seconds * updateRateHz));
}

inline bool allFinite (const float* x, int n) noexcept
{
    for (int i = 0; i < n; ++i)
        if (! std::isfinite (x[i])) return false;
    return true;
}

inline float rms (const float* x, int n) noexcept
{
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double) x[i] * x[i];
    return n > 0 ? (float) std::sqrt (s / n) : 0.0f;
}

/** Fixed integer delay line with preallocated storage. */
class DelayLine
{
public:
    void prepare (int delaySamples, int maxBlock)
    {
        delay = std::max (0, delaySamples);
        buf.assign ((size_t) (delay + maxBlock + 1), 0.0f);
        pos = 0;
    }
    void reset() { std::fill (buf.begin(), buf.end(), 0.0f); pos = 0; }
    int getDelay() const noexcept { return delay; }

    /** in and out may alias. */
    void process (const float* in, float* out, int n) noexcept
    {
        if (delay == 0) { if (in != out) std::copy (in, in + n, out); return; }
        const int size = (int) buf.size();
        for (int i = 0; i < n; ++i)
        {
            const float x = in[i];
            int rd = pos - delay; if (rd < 0) rd += size;
            out[i] = buf[(size_t) rd];
            buf[(size_t) pos] = x;
            if (++pos == size) pos = 0;
        }
    }
private:
    std::vector<float> buf;
    int delay = 0, pos = 0;
};

/** Running minimum over a sliding window, implemented with U sub-windows (Martin-style minimum statistics). */
class MinTracker
{
public:
    void prepare (int framesPerSubWindow, int numSubWindows, float initial)
    {
        V = std::max (1, framesPerSubWindow);
        mins.assign ((size_t) std::max (1, numSubWindows), initial);
        cur = initial; count = 0; idx = 0;
    }
    float push (float v) noexcept
    {
        cur = std::min (cur, v);
        if (++count >= V)
        {
            mins[(size_t) idx] = cur;
            idx = (idx + 1) % (int) mins.size();
            cur = v; count = 0;
        }
        float m = cur;
        for (float x : mins) m = std::min (m, x);
        return m;
    }
private:
    std::vector<float> mins;
    float cur = 0.0f;
    int V = 1, count = 0, idx = 0;
};
} // namespace revoice

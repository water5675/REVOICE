#include "Loudness.h"

namespace revoice
{
void RunningLoudness::prepare (double fs, int numChannels, float seconds)
{
    k.assign ((size_t) std::max (1, numChannels), KWeighting());
    for (auto& w : k) w.prepare (fs);
    coeff = std::exp (-1.0 / (seconds * fs));
    reset();
}
void RunningLoudness::reset() { for (auto& w : k) w.reset(); ms = 1e-9; }

void RunningLoudness::process (const float* const* ch, int numChannels, int n) noexcept
{
    const int C = std::min (numChannels, (int) k.size());
    for (int i = 0; i < n; ++i)
    {
        double s = 0.0;
        for (int c = 0; c < C; ++c) { const float y = k[(size_t) c].process (ch[c][i]); s += (double) y * y; }
        ms = coeff * ms + (1.0 - coeff) * s;
    }
}

float RunningLoudness::getLufs() const noexcept { return (float) (-0.691 + 10.0 * std::log10 (std::max (ms, 1e-12))); }

float integratedLoudness (const float* const* ch, int C, int n, double fs)
{
    const int blk = (int) (0.4 * fs), step = std::max (1, blk / 4);
    if (n < blk || C <= 0) return -70.0f;
    std::vector<std::vector<float>> kw ((size_t) C, std::vector<float> ((size_t) n));
    for (int c = 0; c < C; ++c)
    {
        KWeighting w; w.prepare (fs);
        for (int i = 0; i < n; ++i) kw[(size_t) c][(size_t) i] = w.process (ch[c][i]);
    }
    std::vector<double> z;
    for (int s = 0; s + blk <= n; s += step)
    {
        double acc = 0.0;
        for (int c = 0; c < C; ++c)
            for (int i = 0; i < blk; ++i) { const double v = kw[(size_t) c][(size_t) (s + i)]; acc += v * v; }
        z.push_back (acc / blk);
    }
    auto lufs = [] (double m) { return -0.691 + 10.0 * std::log10 (std::max (m, 1e-12)); };
    double sum = 0; int cnt = 0;
    for (double v : z) if (lufs (v) > -70.0) { sum += v; ++cnt; }
    if (cnt == 0) return -70.0f;
    const double rel = lufs (sum / cnt) - 10.0;
    sum = 0; cnt = 0;
    for (double v : z) if (lufs (v) > -70.0 && lufs (v) > rel) { sum += v; ++cnt; }
    return cnt == 0 ? -70.0f : (float) lufs (sum / cnt);
}
} // namespace revoice

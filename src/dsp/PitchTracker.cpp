#include "PitchTracker.h"

namespace revoice
{
static Biquad normalise (double b0, double b1, double b2, double a0, double a1, double a2)
{
    Biquad q;
    q.b0 = (float) (b0 / a0); q.b1 = (float) (b1 / a0); q.b2 = (float) (b2 / a0);
    q.a1 = (float) (a1 / a0); q.a2 = (float) (a2 / a0);
    return q;
}

Biquad Biquad::lowpass (double fs, double f, double q)
{
    const double w = 2.0 * 3.14159265358979323846 * f / fs, c = std::cos (w), al = std::sin (w) / (2.0 * q);
    return normalise ((1 - c) / 2, 1 - c, (1 - c) / 2, 1 + al, -2 * c, 1 - al);
}
Biquad Biquad::highpass (double fs, double f, double q)
{
    const double w = 2.0 * 3.14159265358979323846 * f / fs, c = std::cos (w), al = std::sin (w) / (2.0 * q);
    return normalise ((1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + al, -2 * c, 1 - al);
}
Biquad Biquad::peaking (double fs, double f, double q, double g)
{
    const double A = std::pow (10.0, g / 40.0), w = 2.0 * 3.14159265358979323846 * f / fs;
    const double c = std::cos (w), al = std::sin (w) / (2.0 * q);
    return normalise (1 + al * A, -2 * c, 1 - al * A, 1 + al / A, -2 * c, 1 - al / A);
}
Biquad Biquad::highShelf (double fs, double f, double q, double g)
{
    const double A = std::pow (10.0, g / 40.0), w = 2.0 * 3.14159265358979323846 * f / fs;
    const double c = std::cos (w), al = std::sin (w) / (2.0 * q), sA = 2.0 * std::sqrt (A) * al;
    return normalise (A * ((A + 1) + (A - 1) * c + sA), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sA),
                      (A + 1) - (A - 1) * c + sA, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sA);
}
Biquad Biquad::lowShelf (double fs, double f, double q, double g)
{
    const double A = std::pow (10.0, g / 40.0), w = 2.0 * 3.14159265358979323846 * f / fs;
    const double c = std::cos (w), al = std::sin (w) / (2.0 * q), sA = 2.0 * std::sqrt (A) * al;
    return normalise (A * ((A + 1) - (A - 1) * c + sA), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - sA),
                      (A + 1) + (A - 1) * c + sA, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - sA);
}

void PitchTracker::prepare (float minHz, float maxHz)
{
    lp1 = Biquad::lowpass (kInternalRate, 2600.0, 0.5412);
    lp2 = Biquad::lowpass (kInternalRate, 2600.0, 1.3066);
    tauMax = (int) std::ceil ((float) kRate / minHz);
    tauMin = std::max (2, (int) std::floor ((float) kRate / maxHz));
    W = 384;
    hist.assign ((size_t) (W + tauMax + 2), 0.0f);
    d.assign ((size_t) tauMax + 2, 0.0f);
    cm.assign ((size_t) tauMax + 2, 1.0f);
    reset();
}

void PitchTracker::reset()
{
    lp1.reset(); lp2.reset(); phase = 0;
    std::fill (hist.begin(), hist.end(), 0.0f);
}

void PitchTracker::push (const float* x, int n) noexcept
{
    for (int i = 0; i < n; ++i)
    {
        const float y = lp2.process (lp1.process (x[i]));
        if (++phase >= kDecim)
        {
            phase = 0;
            std::copy (hist.begin() + 1, hist.end(), hist.begin());
            hist.back() = y;
        }
    }
}

PitchTracker::Result PitchTracker::analyse() noexcept
{
    Result r;
    const int H = (int) hist.size();
    const float* x = hist.data() + (H - W - tauMax);
    double energy = 0.0;
    for (int j = 0; j < W; ++j) energy += (double) x[j] * x[j];
    if (energy < 1e-9 * W) return r;

    d[0] = 0.0f;
    for (int tau = 1; tau <= tauMax; ++tau)
    {
        double s = 0.0;
        for (int j = 0; j < W; ++j) { const double df = x[j] - x[j + tau]; s += df * df; }
        d[(size_t) tau] = (float) s;
    }
    double running = 0.0;
    cm[0] = 1.0f;
    for (int tau = 1; tau <= tauMax; ++tau)
    {
        running += d[(size_t) tau];
        cm[(size_t) tau] = running > 0.0 ? (float) (d[(size_t) tau] * tau / running) : 1.0f;
    }
    int best = -1;
    for (int tau = tauMin; tau < tauMax; ++tau)
    {
        if (cm[(size_t) tau] < 0.15f)
        {
            while (tau + 1 < tauMax && cm[(size_t) tau + 1] < cm[(size_t) tau]) ++tau;
            best = tau; break;
        }
    }
    if (best < 0)
    {
        float mn = 1e9f;
        for (int tau = tauMin; tau < tauMax; ++tau)
            if (cm[(size_t) tau] < mn) { mn = cm[(size_t) tau]; best = tau; }
    }
    if (best <= tauMin || best >= tauMax - 1) { r.aperiodicity = cm[(size_t) std::max (best, 0)]; return r; }

    const float y0 = cm[(size_t) best - 1], y1 = cm[(size_t) best], y2 = cm[(size_t) best + 1];
    const float den = y0 - 2 * y1 + y2;
    const float shift = std::abs (den) > 1e-9f ? clampv (0.5f * (y0 - y2) / den, -0.5f, 0.5f) : 0.0f;
    r.f0 = (float) kRate / ((float) best + shift);
    r.aperiodicity = y1;
    r.voiced = y1 < 0.25f;
    return r;
}
} // namespace revoice

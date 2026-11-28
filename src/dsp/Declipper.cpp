#include "Declipper.h"

namespace revoice
{
void Declipper::prepare (const Config& c, int maxBlock)
{
    cfg = c;
    const size_t cap = (size_t) (cfg.leftContext + cfg.lookahead + maxBlock + 16);
    buf.assign (cap, 0.0f);
    orig.assign (cap, 0.0f);
    peakAt.assign (cap, 0.0f);
    const int p = cfg.arOrder;
    ac.assign ((size_t) p + 1, 0.0);
    a.assign ((size_t) p + 1, 0.0);
    ra.assign ((size_t) p + 1, 0.0);
    tmp.assign ((size_t) p + 1, 0.0);
    band.assign ((size_t) cfg.maxRun * (size_t) cfg.maxRun, 0.0);
    rhs.assign ((size_t) cfg.maxRun, 0.0);
    // peak hold decays ~1 dB per second at 48 kHz
    peakDecay = std::pow (10.0f, -1.0f / 20.0f / (float) kInternalRate);
    reset();
}

void Declipper::reset()
{
    std::fill (buf.begin(), buf.end(), 0.0f);
    std::fill (orig.begin(), orig.end(), 0.0f);
    std::fill (peakAt.begin(), peakAt.end(), 0.0f);
    // prefill `lookahead` zeros so output is delayed by exactly lookahead samples
    base = -cfg.lookahead;
    count = cfg.lookahead;
    finalized = base;
    scanPos = base;
    peak = 0.0f;
    repairedRuns = 0;
}

bool Declipper::isClippedAt (int64_t i, float thr) const noexcept
{
    return std::abs (at (i)) >= thr && thr > 1.0e-4f;
}

void Declipper::process (const float* in, float* out, int n) noexcept
{
    // 1) append
    for (int i = 0; i < n; ++i)
    {
        const size_t w = (size_t) count;
        const float x = in[i];
        buf[w] = x; orig[w] = x;
        peak = std::max (peak * peakDecay, std::abs (x));
        peakAt[w] = peak;
        ++count;
    }

    const int64_t newest = base + count - 1;
    const int64_t limit  = newest - cfg.lookahead;       // last index we may finalise now

    // 2) detect & repair runs that start in [scanPos, limit]
    if (amount > 0.0f)
    {
        const float thrFactor = lerpf (0.999f, 0.99f, amount);   // plateau must sit at the running peak
        const int minRun = amount > 0.6f ? 2 : 3;
        int64_t i = std::max (scanPos, base + 1);
        while (i <= limit)
        {
            const float thr = thrFactor * peakAt[(size_t) (i - base)];
            if (! isClippedAt (i, thr)) { ++i; continue; }
            const bool positive = at (i) > 0.0f;
            int64_t j = i;
            float mn = std::abs (at (i)), mx = mn;
            while (j + 1 <= newest && isClippedAt (j + 1, thr) && ((at (j + 1) > 0.0f) == positive))
            {
                ++j;
                mn = std::min (mn, std::abs (at (j)));
                mx = std::max (mx, std::abs (at (j)));
            }
            const int64_t runEnd = j + 1;           // exclusive
            const int64_t len = runEnd - i;
            const float dev = mx - mn;
            const bool flat = dev <= 0.01f * mx;
            // a clipped plateau has slope discontinuities ("kinks") on both sides; a smooth
            // waveform peak does not (its approach slope is ~3x its own flatness)
            bool kinks = false;
            if (i - 2 >= base && runEnd + 1 <= newest)
            {
                const float dIn  = std::abs (at (i - 1) - at (i - 2));
                const float dOut = std::abs (at (runEnd) - at (runEnd + 1));
                kinks = dIn > 6.0f * dev + 1e-6f && dOut > 6.0f * dev + 1e-6f;
            }
            if (len >= minRun && flat && kinks && runEnd + 4 <= newest)
            {
                repairRun (i, runEnd, newest);
                repairedRuns.fetch_add (1, std::memory_order_relaxed);
            }
            i = runEnd;
        }
        scanPos = std::max (scanPos, limit + 1);
    }
    else
    {
        scanPos = limit + 1;
    }

    // 3) output [finalized, limit] -> exactly n samples (after prefill)
    const float wet = amount <= 0.0f ? 0.0f : std::min (1.0f, amount * 3.0f);
    int o = 0;
    for (int64_t k = finalized; k <= limit && o < n; ++k, ++o)
    {
        const size_t idx = (size_t) (k - base);
        out[o] = orig[idx] + wet * (buf[idx] - orig[idx]);
    }
    for (; o < n; ++o) out[o] = 0.0f;   // cannot happen after prefill; defensive
    finalized = limit + 1;

    // 4) discard history older than leftContext before `finalized`
    const int64_t keepFrom = std::max (base, finalized - cfg.leftContext);
    const int64_t drop = keepFrom - base;
    if (drop > 0)
    {
        const size_t rem = (size_t) (count - drop);
        std::copy (buf.begin() + drop, buf.begin() + drop + (int64_t) rem, buf.begin());
        std::copy (orig.begin() + drop, orig.begin() + drop + (int64_t) rem, orig.begin());
        std::copy (peakAt.begin() + drop, peakAt.begin() + drop + (int64_t) rem, peakAt.begin());
        base += drop;
        count -= drop;
    }
}

void Declipper::repairRun (int64_t s, int64_t e, int64_t newest) noexcept
{
    const int m = (int) (e - s);
    const int Lw = (int) std::min<int64_t> (cfg.leftContext, s - base);
    const int Rw = (int) std::min<int64_t> (cfg.leftContext, newest - e + 1);
    int p = std::min (cfg.arOrder, std::min (Rw, Lw));
    p = std::min (p, (Lw + Rw) / 3);

    auto cubicBridge = [&]()
    {
        const float x0 = at (s - 1), x1 = at (e);
        const float d0 = (s - 2 >= base) ? at (s - 1) - at (s - 2) : 0.0f;
        const float d1 = (e + 1 <= newest) ? at (e + 1) - at (e) : 0.0f;
        const float T = (float) (m + 1);
        for (int k = 1; k <= m; ++k)
        {
            const float t = (float) k / T;
            const float h00 = 2 * t * t * t - 3 * t * t + 1, h10 = t * t * t - 2 * t * t + t;
            const float h01 = -2 * t * t * t + 3 * t * t,  h11 = t * t * t - t * t;
            const float v = h00 * x0 + h10 * T * d0 + h01 * x1 + h11 * T * d1;
            float& y = at (s + k - 1);
            const float c = orig[(size_t) (s + k - 1 - base)];
            y = (std::signbit (v) == std::signbit (c) && std::abs (v) >= std::abs (c)) ? v : c;
        }
    };

    // Long gaps: a cubic bridge is unreliable (it can overshoot badly), so only very short gaps use it;
    // gaps that exceed what the context supports are left untouched (conservative).
    if (p < 4 || s - 2 < base) { if (m <= 12) cubicBridge(); return; }
    if (m > cfg.maxRun || m > (Lw + Rw) / 2) return;

    // --- AR estimation (autocorrelation over left and right context, gap excluded)
    for (int l = 0; l <= p; ++l)
    {
        double acc = 0.0;
        for (int64_t t = s - Lw + l; t < s; ++t) acc += (double) at (t) * at (t - l);
        for (int64_t t = e + l; t < e + Rw; ++t) acc += (double) at (t) * at (t - l);
        ac[(size_t) l] = acc;
    }
    if (ac[0] <= 1e-12) { if (m <= 12) cubicBridge(); return; }
    ac[0] *= 1.0 + 1e-5;

    // Levinson-Durbin
    std::fill (a.begin(), a.end(), 0.0);
    a[0] = 1.0;
    double err = ac[0];
    for (int i = 1; i <= p; ++i)
    {
        double acc = ac[(size_t) i];
        for (int j = 1; j < i; ++j) acc += a[(size_t) j] * ac[(size_t) (i - j)];
        const double k = -acc / err;
        for (int j = 0; j <= i; ++j) tmp[(size_t) j] = a[(size_t) j];
        for (int j = 1; j < i; ++j) a[(size_t) j] = tmp[(size_t) j] + k * tmp[(size_t) (i - j)];
        a[(size_t) i] = k;
        err *= (1.0 - k * k);
        if (err <= 1e-15) { if (m <= 12) cubicBridge(); return; }
    }
    // autocorrelation of the AR polynomial
    for (int l = 0; l <= p; ++l)
    {
        double acc = 0.0;
        for (int k = 0; k + l <= p; ++k) acc += a[(size_t) k] * a[(size_t) (k + l)];
        ra[(size_t) l] = acc;
    }

    // --- build banded SPD system  T x_u = b
    double* A = band.data();
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < m; ++j)
        {
            const int d = std::abs (i - j);
            A[(size_t) i * (size_t) m + (size_t) j] = d <= p ? ra[(size_t) d] : 0.0;
        }
        A[(size_t) i * (size_t) m + (size_t) i] += 1e-9 * ra[0];
        double b = 0.0;
        for (int d = -p; d <= p; ++d)
        {
            const int64_t t = s + i + d;
            if (t >= s && t < e) continue;
            if (t < base || t > newest) continue;
            b -= ra[(size_t) std::abs (d)] * (double) at (t);
        }
        rhs[(size_t) i] = b;
    }

    // --- banded Cholesky (in place, lower)
    for (int i = 0; i < m; ++i)
    {
        const int j0 = std::max (0, i - p);
        for (int k = j0; k <= i; ++k)
        {
            double sum = A[(size_t) i * (size_t) m + (size_t) k];
            for (int j = std::max (j0, std::max (0, k - p)); j < k; ++j)
                sum -= A[(size_t) i * (size_t) m + (size_t) j] * A[(size_t) k * (size_t) m + (size_t) j];
            if (i == k)
            {
                if (sum <= 0.0) { if (m <= 12) cubicBridge(); return; }
                A[(size_t) i * (size_t) m + (size_t) i] = std::sqrt (sum);
            }
            else
                A[(size_t) i * (size_t) m + (size_t) k] = sum / A[(size_t) k * (size_t) m + (size_t) k];
        }
    }
    // forward
    for (int i = 0; i < m; ++i)
    {
        double sum = rhs[(size_t) i];
        for (int j = std::max (0, i - p); j < i; ++j) sum -= A[(size_t) i * (size_t) m + (size_t) j] * rhs[(size_t) j];
        rhs[(size_t) i] = sum / A[(size_t) i * (size_t) m + (size_t) i];
    }
    // backward
    for (int i = m - 1; i >= 0; --i)
    {
        double sum = rhs[(size_t) i];
        for (int j = i + 1; j <= std::min (m - 1, i + p); ++j) sum -= A[(size_t) j * (size_t) m + (size_t) i] * rhs[(size_t) j];
        rhs[(size_t) i] = sum / A[(size_t) i * (size_t) m + (size_t) i];
    }

    // --- write back with sign/magnitude constraint and a sanity cap (+15 dB over the clip level)
    for (int i = 0; i < m; ++i)
    {
        const float c = orig[(size_t) (s + i - base)];
        float v = (float) rhs[(size_t) i];
        if (! std::isfinite (v)) v = c;
        if (std::signbit (v) != std::signbit (c) || std::abs (v) < std::abs (c)) v = c;
        const float cap = std::abs (c) * 3.0f;   // <= +9.5 dB above the clip level
        v = clampv (v, -cap, cap);
        at (s + i) = v;
    }
}

void Declipper::processOffline (float* x, int n, float amountIn, int64_t* runsOut)
{
    Declipper d;
    Config c; c.lookahead = 4096; c.leftContext = 2048; c.arOrder = 32; c.maxRun = 512;
    const int blk = 4096;
    d.prepare (c, blk);
    d.setAmount (amountIn);
    std::vector<float> tmpIn ((size_t) blk), tmpOut ((size_t) blk);
    std::vector<float> y ((size_t) n + (size_t) c.lookahead, 0.0f);
    int64_t pos = 0; const int64_t total = (int64_t) n + c.lookahead;
    int64_t written = 0;
    while (pos < total)
    {
        const int len = (int) std::min<int64_t> (blk, total - pos);
        for (int i = 0; i < len; ++i) tmpIn[(size_t) i] = (pos + i < n) ? x[pos + i] : 0.0f;
        d.process (tmpIn.data(), tmpOut.data(), len);
        for (int i = 0; i < len; ++i) y[(size_t) (written + i)] = tmpOut[(size_t) i];
        written += len; pos += len;
    }
    for (int i = 0; i < n; ++i) x[i] = y[(size_t) (i + c.lookahead)];
    if (runsOut) *runsOut = d.getRepairedRuns();
}
} // namespace revoice

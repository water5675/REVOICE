#include "Resampler.h"

namespace revoice
{
static double besselI0 (double x)
{
    double sum = 1.0, term = 1.0;
    const double y = x * x * 0.25;
    for (int k = 1; k < 64; ++k)
    {
        term *= y / ((double) k * k);
        sum += term;
        if (term < 1e-12 * sum) break;
    }
    return sum;
}

void PolyphaseResampler::prepare (int inRate, int outRate, int tapsPerPhase, float cutoffFraction,
                                  int extraDelayHigh, int maxInputBlock)
{
    fsIn = inRate; fsOut = outRate;
    const int g = gcd (fsIn, fsOut);
    L = fsOut / g;
    M = fsIn / g;

    if (L == 1 && M == 1)
    {
        K = 1; J = 1; delayHigh = 0;
        phaseTaps.assign (1, 1.0f);
        if (extraDelayHigh > 0)
        {
            // pure delay in bypass mode
            K = extraDelayHigh + 1; J = K;
            phaseTaps.assign ((size_t) J, 0.0f);
            phaseTaps[(size_t) extraDelayHigh] = 1.0f;
            delayHigh = extraDelayHigh;
        }
    }
    else
    {
        // odd symmetric prototype length => integer group delay
        int K0 = tapsPerPhase * L + 1;
        if ((K0 & 1) == 0) ++K0;
        const double highRate = (double) fsIn * L;
        const double cutoffHz = cutoffFraction * 0.5 * (double) std::min (fsIn, fsOut);
        const double fc = cutoffHz / highRate;              // cycles per high-rate sample
        const double beta = 9.0;                            // ~90 dB stopband
        const double centre = (K0 - 1) * 0.5;
        const double i0b = besselI0 (beta);

        std::vector<double> h ((size_t) K0);
        for (int k = 0; k < K0; ++k)
        {
            const double t = k - centre;
            const double x = 2.0 * fc * t;
            const double sinc = std::abs (x) < 1e-12 ? 1.0 : std::sin (3.14159265358979323846 * x) / (3.14159265358979323846 * x);
            const double r = t / centre;
            const double w = besselI0 (beta * std::sqrt (std::max (0.0, 1.0 - r * r))) / i0b;
            h[(size_t) k] = 2.0 * fc * sinc * w * (double) L;
        }

        K = K0 + std::max (0, extraDelayHigh);
        J = (K + L - 1) / L;
        delayHigh = (int64_t) ((K0 - 1) / 2) + std::max (0, extraDelayHigh);

        phaseTaps.assign ((size_t) L * (size_t) J, 0.0f);
        for (int p = 0; p < L; ++p)
            for (int j = 0; j < J; ++j)
            {
                const int idx = p + j * L - std::max (0, extraDelayHigh);
                if (idx >= 0 && idx < K0)
                    phaseTaps[(size_t) p * (size_t) J + (size_t) j] = (float) h[(size_t) idx];
            }
    }

    int ringSize = 1;
    while (ringSize < J + maxInputBlock + 8) ringSize <<= 1;
    ring.assign ((size_t) ringSize, 0.0f);
    ringMask = ringSize - 1;
    reset();
}

void PolyphaseResampler::reset()
{
    std::fill (ring.begin(), ring.end(), 0.0f);
    inCount = 0;
    outPhaseNum = 0;
}

int PolyphaseResampler::process (const float* in, int nIn, float* out, int maxOut) noexcept
{
    int written = 0;
    int consumed = 0;

    // Interleave consumption of input with production of output so the ring never needs to hold
    // more than one block.
    while (true)
    {
        const int64_t base = outPhaseNum / L;     // newest input index needed
        if (base >= inCount)
        {
            if (consumed >= nIn) break;
            ring[(size_t) (inCount & ringMask)] = in[consumed++];
            ++inCount;
            continue;
        }
        if (written >= maxOut) break;

        const int ph = (int) (outPhaseNum % L);
        const float* taps = phaseTaps.data() + (size_t) ph * (size_t) J;
        float acc = 0.0f;
        for (int j = 0; j < J; ++j)
        {
            const int64_t idx = base - j;
            if (idx < 0) break;
            acc += taps[j] * ring[(size_t) (idx & ringMask)];
        }
        out[written++] = acc;
        outPhaseNum += M;
    }
    return written;
}
std::vector<float> resampleOffline (const float* in, int n, int fsIn, int fsOut)
{
    if (fsIn == fsOut) return std::vector<float> (in, in + n);
    constexpr int blk = 4096;
    PolyphaseResampler rs;
    rs.prepare (fsIn, fsOut, 64, 0.92f, 0, blk);
    // pad the high-rate delay to a multiple of M so the output delay is an exact integer
    const int64_t M = rs.getM();
    const int extra = (int) ((M - rs.getDelayHigh() % M) % M);
    if (extra) rs.prepare (fsIn, fsOut, 64, 0.92f, extra, blk);
    const int skip = (int) (rs.getDelayHigh() / M);
    const int nOut = (int) std::llround ((double) n * fsOut / fsIn);
    std::vector<float> out; out.reserve ((size_t) (nOut + skip + 2 * blk));
    std::vector<float> chunk ((size_t) blk), tmp ((size_t) rs.maxOutputFor (blk) + 8);
    const int total = n + 2 * blk;
    for (int pos = 0; pos < total; pos += blk)
    {
        for (int i = 0; i < blk; ++i) chunk[(size_t) i] = pos + i < n ? in[pos + i] : 0.0f;
        const int m = rs.process (chunk.data(), blk, tmp.data(), (int) tmp.size());
        out.insert (out.end(), tmp.begin(), tmp.begin() + m);
    }
    std::vector<float> res ((size_t) nOut, 0.0f);
    for (int i = 0; i < nOut; ++i) if ((size_t) (i + skip) < out.size()) res[(size_t) i] = out[(size_t) (i + skip)];
    return res;
}
} // namespace revoice

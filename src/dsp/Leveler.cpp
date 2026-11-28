#include "Leveler.h"
#include "Resampler.h"
#include <limits>

namespace revoice
{
// ---------------------------------------------------------------- live
void LiveLeveler::prepare (int blockSize)
{
    kw.prepare (kInternalRate);
    const float blocksPerSec = (float) kInternalRate / (float) blockSize;
    aPhrase = onePoleCoeff (1.6f, blocksPerSec);
    aGain = onePoleCoeff (0.3f, blocksPerSec);
    aMaxDecay = 3.0f / blocksPerSec;                       // gate reference decays 3 dB/s
    aAtt = onePoleCoeff (0.005f, (float) kInternalRate);
    aRel = onePoleCoeff (0.12f, (float) kInternalRate);
    aRms = onePoleCoeff (0.01f, (float) kInternalRate);
    aLimRel = onePoleCoeff (0.08f, (float) kInternalRate);
    delay.assign ((size_t) kLimiterLookahead + 1, 0.0f);
    peakWin.assign ((size_t) kLimiterLookahead + 1, 0.0f);
    reset();
}

void LiveLeveler::reset()
{
    kw.reset(); phraseMs = 0.0f; gainDb = 0.0f; maxLoud = -70.0f; compEnv = 0.0f; rmsAcc = 0.0f; limGain = 1.0f; init = false;
    std::fill (delay.begin(), delay.end(), 0.0f); std::fill (peakWin.begin(), peakWin.end(), 0.0f); dpos = 0;
}

void LiveLeveler::process (float* x, int n, float amount) noexcept
{
    // 1) phrase loudness (K-weighted, gated) -> target gain
    double ms = 0.0;
    for (int i = 0; i < n; ++i) { const float k = kw.process (x[i]); ms += (double) k * k; }
    ms /= std::max (1, n);
    const float blockDb = (float) (-0.691 + 10.0 * std::log10 (ms + 1e-12));
    maxLoud = std::max (maxLoud - aMaxDecay, blockDb);
    float targetDb = gainDb;
    if (amount > 0.0f && blockDb > maxLoud - 30.0f && blockDb > -60.0f)
    {
        phraseMs = init ? aPhrase * phraseMs + (1.0f - aPhrase) * (float) ms : (float) ms;
        init = true;
        const float phraseDb = -0.691f + 10.0f * std::log10 (phraseMs + 1e-12f);
        targetDb = clampv (kLevelerTargetLufs - phraseDb, -8.0f * amount, 8.0f * amount);
    }
    if (amount <= 0.0f) targetDb = 0.0f;
    const float g0 = dbToGain (gainDb);
    gainDb = aGain * gainDb + (1.0f - aGain) * targetDb;
    const float g1 = dbToGain (gainDb);

    const float ratio = 1.0f + 2.0f * amount, thrDb = -15.0f;
    const float ceiling = dbToGain (kLimiterCeilingDb);
    const int L = kLimiterLookahead, size = L + 1;
    for (int i = 0; i < n; ++i)
    {
        float v = x[i] * (g0 + (g1 - g0) * (float) (i + 1) / (float) n);
        // 2) gentle RMS compressor
        if (amount > 0.0f)
        {
            rmsAcc = aRms * rmsAcc + (1.0f - aRms) * v * v;
            const float r = std::sqrt (rmsAcc);
            compEnv = r > compEnv ? aAtt * compEnv + (1.0f - aAtt) * r : aRel * compEnv + (1.0f - aRel) * r;
            const float lvl = gainToDb (compEnv, -120.0f);
            if (lvl > thrDb) v *= dbToGain ((thrDb - lvl) * (1.0f - 1.0f / ratio));
        }
        // 3) look-ahead peak limiter (always active: protects the -1 dBFS ceiling)
        peakWin[(size_t) dpos] = std::abs (v);
        float pk = 0.0f;
        for (float p : peakWin) pk = std::max (pk, p);
        // the limiter only works when the Leveler is on: de-clipping restores peaks above the clip level on purpose
        const float need = (amount > 0.0f && pk > ceiling) ? ceiling / pk : 1.0f;
        limGain = need < limGain ? need : aLimRel * limGain + (1.0f - aLimRel) * need;
        const int rd = (dpos + 1) % size;           // oldest sample = L samples ago
        const float out = delay[(size_t) rd] * limGain;
        delay[(size_t) dpos] = v;
        dpos = rd;
        x[i] = amount > 0.0f ? clampv (out, -ceiling, ceiling) : out;
    }
}

// ---------------------------------------------------------------- offline
static void normaliseAndLimit (juce::AudioBuffer<float>& buf, double fsD, float targetLufs, float& minG, int& limited, float ceilingDb = kLimiterCeilingDb)
{
    const int C = buf.getNumChannels(), N = buf.getNumSamples();
    const int fs = (int) std::lround (fsD);
    // 3) normalise to the target loudness, then true-peak limit (4x oversampled peak detection)
    const float lufs = integratedLoudness (buf.getArrayOfReadPointers(), C, N, fsD);
    if (lufs > -69.0f && std::isfinite (targetLufs)) buf.applyGain (dbToGain (targetLufs - lufs));
    std::vector<float> tp ((size_t) N, 0.0f);
    for (int c = 0; c < C; ++c)
    {
        auto up = resampleOffline (buf.getReadPointer (c), N, fs, fs * 4);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < 4; ++j)
                if ((size_t) (4 * i + j) < up.size()) tp[(size_t) i] = std::max (tp[(size_t) i], std::abs (up[(size_t) (4 * i + j)]));
    }
    const float ceiling = dbToGain (ceilingDb);
    const int la = std::max (1, (int) (0.002 * fs));
    std::vector<float> need ((size_t) N), gmin ((size_t) N), gg ((size_t) N);
    for (int i = 0; i < N; ++i) need[(size_t) i] = tp[(size_t) i] > ceiling ? ceiling / tp[(size_t) i] : 1.0f;
    for (int i = 0; i < N; ++i)
    {
        float m = 1.0f;
        for (int j = std::max (0, i - la); j <= std::min (N - 1, i + la); ++j) m = std::min (m, need[(size_t) j]);
        gmin[(size_t) i] = m;
    }
    const float aL = std::exp (-1.0f / (0.08f * fs));
    float cur = 1.0f; minG = 1.0f; limited = 0;
    for (int i = 0; i < N; ++i)
    {
        const float v = gmin[(size_t) i];
        cur = v < cur ? v : aL * cur + (1 - aL) * v;
        gg[(size_t) i] = cur;
    }
    for (int i = 0; i < N; ++i)   // short moving average, padded with unity gain at the edges
    {
        double s = 0.0;
        for (int j = i - la / 2; j < i - la / 2 + la; ++j) s += (j >= 0 && j < N) ? gg[(size_t) j] : 1.0;
        const float g = std::min ((float) (s / la), gmin[(size_t) i] > 0.999f ? 1.0f : (float) (s / la));
        minG = std::min (minG, g); if (g < dbToGain (-1.0f)) ++limited;
        for (int c = 0; c < C; ++c) { float* x = buf.getWritePointer (c); x[i] = clampv (x[i] * g, -ceiling, ceiling); }
    }
}

void levelOffline (juce::AudioBuffer<float>& buf, double fsD, float amount, juce::String* report)
{
    const int C = buf.getNumChannels(), N = buf.getNumSamples();
    const int fs = (int) std::lround (fsD);
    if (amount <= 0.0f || C == 0 || N < fs) return;

    // 1) phrase loudness (400 ms K-weighted, gated), centred 1.6 s phrase window, ride to target
    std::vector<double> pw ((size_t) N, 0.0);
    for (int c = 0; c < C; ++c)
    {
        KWeighting k; k.prepare (fsD);
        const float* x = buf.getReadPointer (c);
        for (int i = 0; i < N; ++i) { const float v = k.process (x[i]); pw[(size_t) i] += (double) v * v / C; }
    }
    std::vector<double> cs ((size_t) N + 1, 0.0);
    for (int i = 0; i < N; ++i) cs[(size_t) i + 1] = cs[(size_t) i] + pw[(size_t) i];
    const int hop = fs / 100, win = (int) (0.4 * fs), F = N / hop + 1;
    std::vector<double> lk ((size_t) F);
    double lmax = -200.0;
    for (int f = 0; f < F; ++f)
    {
        const int c0 = f * hop, lo = std::max (0, c0 - win / 2), hi = std::min (N, c0 + win / 2);
        const double ms = (cs[(size_t) hi] - cs[(size_t) lo]) / std::max (1, hi - lo);
        lk[(size_t) f] = -0.691 + 10.0 * std::log10 (ms + 1e-12);
        lmax = std::max (lmax, lk[(size_t) f]);
    }
    const int half = 80;   // +/- 0.8 s
    std::vector<double> gdb ((size_t) F, 0.0);
    double last = 0.0;
    for (int f = 0; f < F; ++f)
    {
        double s = 0.0; int cnt = 0;
        for (int j = std::max (0, f - half); j < std::min (F, f + half); ++j)
            if (lk[(size_t) j] > lmax - 30.0) { s += std::pow (10.0, lk[(size_t) j] / 10.0); ++cnt; }
        if (cnt > 0) last = clampv ((double) kLevelerTargetLufs - 10.0 * std::log10 (s / cnt), -8.0 * amount, 8.0 * amount);
        gdb[(size_t) f] = last;      // holds through gaps
    }
    {   // zero-phase smoothing (~0.3 s)
        const double a = std::exp (-2.0 * 3.14159265358979 * 0.6 / 100.0);
        for (int f = 1; f < F; ++f) gdb[(size_t) f] = a * gdb[(size_t) f - 1] + (1 - a) * gdb[(size_t) f];
        for (int f = F - 2; f >= 0; --f) gdb[(size_t) f] = a * gdb[(size_t) f + 1] + (1 - a) * gdb[(size_t) f];
    }
    for (int i = 0; i < N; ++i)
    {
        const double pos = (double) i / hop;
        const int f0 = std::min (F - 1, (int) pos), f1 = std::min (F - 1, f0 + 1);
        const double g = gdb[(size_t) f0] + (pos - f0) * (gdb[(size_t) f1] - gdb[(size_t) f0]);
        const float gl = (float) std::pow (10.0, g / 20.0);
        for (int c = 0; c < C; ++c) buf.getWritePointer (c)[i] *= gl;
    }

    // 1b) word level: bring each word (~300 ms) to the target as well, only on vocal frames, so quieter words and
    //     line endings come up and louder words come down; breaths / gaps keep the surrounding gain (never boosted)
    float wordRangeDb = 0.0f;
    {
        std::fill (pw.begin(), pw.end(), 0.0);
        for (int c = 0; c < C; ++c)
        {
            KWeighting k; k.prepare (fsD);
            const float* x = buf.getReadPointer (c);
            for (int i = 0; i < N; ++i) { const float v = k.process (x[i]); pw[(size_t) i] += (double) v * v / C; }
        }
        for (int i = 0; i < N; ++i) cs[(size_t) i + 1] = cs[(size_t) i] + pw[(size_t) i];
        auto loudAt = [&] (int f, int w)
        {
            const int c0 = f * hop, lo = std::max (0, c0 - w / 2), hi = std::min (N, c0 + w / 2);
            return -0.691 + 10.0 * std::log10 ((cs[(size_t) hi] - cs[(size_t) lo]) / std::max (1, hi - lo) + 1e-12);
        };
        std::vector<double> l120 ((size_t) F);
        double lm = -200.0;
        for (int f = 0; f < F; ++f) { l120[(size_t) f] = loudAt (f, (int) (0.12 * fs)); lm = std::max (lm, l120[(size_t) f]); }
        std::vector<char> vocal ((size_t) F);
        for (int f = 0; f < F; ++f)
            vocal[(size_t) f] = l120[(size_t) f] > (double) kLevelerTargetLufs - 12.0 && l120[(size_t) f] > lm - 30.0;
        const int wh = 15;   // +/- 150 ms  (~300 ms word window)
        std::vector<double> wg ((size_t) F, 0.0);
        double held = 0.0;
        for (int f = 0; f < F; ++f)
        {
            if (vocal[(size_t) f])
            {
                double sum = 0.0; int cnt = 0;
                for (int j = std::max (0, f - wh); j < std::min (F, f + wh + 1); ++j)
                    if (vocal[(size_t) j]) { sum += std::pow (10.0, l120[(size_t) j] / 10.0); ++cnt; }
                held = clampv ((double) kLevelerTargetLufs - 10.0 * std::log10 (sum / std::max (1, cnt)), -6.0 * amount, 6.0 * amount);
            }
            wg[(size_t) f] = vocal[(size_t) f] ? held : std::min (held, 0.0);   // never boost breaths / gaps
        }
        const double a = std::exp (-2.0 * 3.14159265358979 * 4.0 / 100.0);     // ~40 ms, zero-phase
        for (int f = 1; f < F; ++f) wg[(size_t) f] = a * wg[(size_t) f - 1] + (1 - a) * wg[(size_t) f];
        for (int f = F - 2; f >= 0; --f) wg[(size_t) f] = a * wg[(size_t) f + 1] + (1 - a) * wg[(size_t) f];
        double wmin = 0, wmax = 0;
        for (int i = 0; i < N; ++i)
        {
            const double pos = (double) i / hop;
            const int f0 = std::min (F - 1, (int) pos), f1 = std::min (F - 1, f0 + 1);
            const double g = wg[(size_t) f0] + (pos - f0) * (wg[(size_t) f1] - wg[(size_t) f0]);
            wmin = std::min (wmin, g); wmax = std::max (wmax, g);
            const float gl = (float) std::pow (10.0, g / 20.0);
            for (int c = 0; c < C; ++c) buf.getWritePointer (c)[i] *= gl;
        }
        wordRangeDb = (float) (wmax - wmin);
    }

    // 2) gentle RMS compressor (threshold at the 90th percentile of the vocal's 10 ms RMS)
    std::vector<float> rmsDb ((size_t) N);
    {
        const int w = fs / 100; double acc = 0.0;
        std::vector<double> m2 ((size_t) N, 0.0);
        for (int c = 0; c < C; ++c) { const float* x = buf.getReadPointer (c); for (int i = 0; i < N; ++i) m2[(size_t) i] += (double) x[i] * x[i] / C; }
        for (int i = 0; i < N; ++i)
        {
            acc += m2[(size_t) i]; if (i >= w) acc -= m2[(size_t) (i - w)];
            rmsDb[(size_t) i] = (float) (10.0 * std::log10 (std::max (acc, 0.0) / w + 1e-18));
        }
    }
    const float rmax = *std::max_element (rmsDb.begin(), rmsDb.end());
    std::vector<float> loud; loud.reserve ((size_t) N / 4);
    for (float v : rmsDb) if (v > rmax - 40.0f) loud.push_back (v);
    float compGr95 = 0.0f;
    if (! loud.empty())
    {
        std::nth_element (loud.begin(), loud.begin() + (long) (loud.size() * 9 / 10), loud.end());
        const float thr = loud[loud.size() * 9 / 10];
        const float ratio = 1.0f + 2.0f * amount;
        const float aA = std::exp (-1.0f / (0.005f * fs)), aR = std::exp (-1.0f / (0.12f * fs));
        std::vector<float> gr ((size_t) N);
        float env = -120.0f;
        for (int i = 0; i < N; ++i)
        {
            const float v = rmsDb[(size_t) i];
            env = v > env ? aA * env + (1 - aA) * v : aR * env + (1 - aR) * v;
            gr[(size_t) i] = env > thr ? (thr - env) * (1.0f - 1.0f / ratio) : 0.0f;
        }
        std::vector<float> tmp = gr; std::sort (tmp.begin(), tmp.end());
        compGr95 = -tmp[tmp.size() / 20];
        for (int i = 0; i < N; ++i) { const float g = dbToGain (gr[(size_t) i]); for (int c = 0; c < C; ++c) buf.getWritePointer (c)[i] *= g; }
    }

    float minG = 1.0f; int limited = 0;
    normaliseAndLimit (buf, fsD, kLevelerTargetLufs, minG, limited);
    if (report != nullptr)
        *report = "Leveler: phrases and words to " + juce::String (kLevelerTargetLufs, 0) + " LUFS (word gain range "
                  + juce::String (wordRangeDb, 1) + " dB), compressor " + juce::String (compGr95, 1)
                  + " dB (95th pct), limiter max " + juce::String (gainToDb (minG), 1) + " dB (" + juce::String (100.0 * limited / N, 2) + " % of time > 1 dB)";
}

static float crestParts (const float* x, int n, double fsD, float& peakDb)
{
    peakDb = -150.0f;
    const int fs = (int) std::lround (fsD);
    if (n < fs / 10) return 0.0f;
    const int w = std::max (1, fs / 20);
    std::vector<float> env ((size_t) n);
    double acc = 0.0;
    for (int i = 0; i < n; ++i)
    {
        acc += (double) x[i] * x[i]; if (i >= w) acc -= (double) x[i - w] * x[i - w];
        env[(size_t) i] = (float) std::sqrt (std::max (0.0, acc) / w);
    }
    const float emax = *std::max_element (env.begin(), env.end());
    if (emax <= 0.0f) return 0.0f;
    std::vector<float> pk; pk.reserve ((size_t) n / 2);
    double ms = 0.0;
    for (int i = 0; i < n; ++i)
        if (env[(size_t) i] > emax * 0.05f) { pk.push_back (std::abs (x[i])); ms += (double) x[i] * x[i]; }
    if (pk.empty() || ms <= 0.0) return 0.0f;
    const size_t q = pk.size() * 999 / 1000;
    std::nth_element (pk.begin(), pk.begin() + (long) q, pk.end());
    peakDb = gainToDb (pk[q]);
    return gainToDb (pk[q] / (float) std::sqrt (ms / (double) pk.size()));
}

float crestFactorDb (const float* x, int n, double fsD) { float p; return crestParts (x, n, fsD, p); }

/** One look-ahead RMS compressor on all channels (non-causal: centred RMS detector, attack/release envelope,
    zero-phase gain smoothing), threshold at a percentile of the vocal's 10 ms RMS. Offline only. */
static void compressStage (juce::AudioBuffer<float>& buf, int fs, float pct, float ratio, float attS, float relS, float rmsMs)
{
    const int C = buf.getNumChannels(), N = buf.getNumSamples();
    if (ratio <= 1.001f || N < 16) return;
    std::vector<double> m2 ((size_t) N, 0.0), cs ((size_t) N + 1, 0.0);
    for (int c = 0; c < C; ++c) { const float* x = buf.getReadPointer (c); for (int i = 0; i < N; ++i) m2[(size_t) i] += (double) x[i] * x[i] / C; }
    for (int i = 0; i < N; ++i) cs[(size_t) i + 1] = cs[(size_t) i] + m2[(size_t) i];
    auto centredRms = [&] (int i, int w)
    {
        const int lo = std::max (0, i - w / 2), hi = std::min (N, i - w / 2 + w);
        return std::sqrt (std::max (0.0, cs[(size_t) hi] - cs[(size_t) lo]) / (double) w);
    };
    // threshold: percentile of the 10 ms RMS (dB) over the active part
    std::vector<float> loud; loud.reserve ((size_t) N / 4);
    {
        const int w10 = std::max (1, fs / 100);
        std::vector<float> e ((size_t) N);
        float emax = -200.0f;
        for (int i = 0; i < N; ++i) { e[(size_t) i] = gainToDb ((float) centredRms (i, w10), -180.0f); emax = std::max (emax, e[(size_t) i]); }
        for (float v : e) if (v > emax - 40.0f) loud.push_back (v);
    }
    if (loud.empty()) return;
    const size_t q = std::min (loud.size() - 1, (size_t) ((float) loud.size() * pct));
    std::nth_element (loud.begin(), loud.begin() + (long) q, loud.end());
    const float thr = loud[q];
    const int w = std::max (1, (int) (rmsMs * 0.001f * (float) fs));
    const double aA = std::exp (-1.0 / (attS * fs)), aR = std::exp (-1.0 / (relS * fs));
    std::vector<double> gr ((size_t) N);
    double envR = 0.0, envA = 0.0;
    for (int i = 0; i < N; ++i)
    {
        const double e = centredRms (i, w);
        envR = aR * envR + (1.0 - aR) * e;
        envA = aA * envA + (1.0 - aA) * e;
        const double lvl = 20.0 * std::log10 (std::max (envR, envA) + 1e-9);
        gr[(size_t) i] = lvl > thr ? (thr - lvl) * (1.0 - 1.0 / ratio) : 0.0;
    }
    const double a = std::exp (-2.0 * 3.14159265358979 * 40.0 / fs);     // zero-phase 40 Hz smoothing of the gain
    for (int i = 1; i < N; ++i) gr[(size_t) i] = a * gr[(size_t) i - 1] + (1.0 - a) * gr[(size_t) i];
    for (int i = N - 2; i >= 0; --i) gr[(size_t) i] = a * gr[(size_t) i + 1] + (1.0 - a) * gr[(size_t) i];
    for (int i = 0; i < N; ++i)
    {
        const float g = (float) std::pow (10.0, gr[(size_t) i] / 20.0);
        for (int c = 0; c < C; ++c) buf.getWritePointer (c)[i] *= g;
    }
}

static float monoCrest (const juce::AudioBuffer<float>& b, double fs, float* peakDb = nullptr)
{
    const int C = b.getNumChannels(), N = b.getNumSamples();
    std::vector<float> m ((size_t) N, 0.0f);
    for (int c = 0; c < C; ++c) juce::FloatVectorOperations::addWithMultiply (m.data(), b.getReadPointer (c), 1.0f / (float) C, N);
    float p = 0.0f;
    const float c = crestParts (m.data(), N, fs, p);
    if (peakDb != nullptr) *peakDb = p;
    return c;
}

void matchDynamicsOffline (juce::AudioBuffer<float>& buf, double fsD, float amount, float refCrestDb, float targetLufs, juce::String* report)
{
    const int C = buf.getNumChannels(), N = buf.getNumSamples();
    const int fs = (int) std::lround (fsD);
    if (amount <= 0.0f || C == 0 || N < fs) return;
    const float before = monoCrest (buf, fsD);
    const float inLufs = integratedLoudness (buf.getArrayOfReadPointers(), C, N, fsD);
    if (inLufs < -69.0f) return;
    auto apply = [&] (float s)
    {
        juce::AudioBuffer<float> t; t.makeCopyOf (buf);
        compressStage (t, fs, 0.50f, 1.0f + 2.0f * s, 0.015f, 0.25f, 30.0f);   // slow: evens out syllables (3:1 at full)
        compressStage (t, fs, 0.75f, 1.0f + 3.0f * s, 0.003f, 0.07f, 5.0f);    // fast: catches syllable peaks (4:1 at full)
        return t;
    };
    // only as much as it takes to reach the reference's peak-to-average ratio (never more than `amount`)
    float s = 0.0f;
    if (before > refCrestDb + 0.3f)
    {
        auto full = apply (amount);
        if (monoCrest (full, fsD) >= refCrestDb) s = amount;
        else
        {
            float lo = 0.0f, hi = amount;
            for (int it = 0; it < 6; ++it)
            {
                const float mid = 0.5f * (lo + hi);
                auto t = apply (mid);
                if (monoCrest (t, fsD) > refCrestDb) lo = mid; else hi = mid;
            }
            s = 0.5f * (lo + hi);
        }
    }
    if (s > 0.0f)
    {
        auto t = apply (s);
        for (int c = 0; c < C; ++c) buf.copyFrom (c, 0, t, c, 0, N);
    }
    // normalise, then look-ahead true-peak limit; if the compressors could not reach the reference's
    // peak-to-average ratio, the limiter ceiling moves down to shave the remaining spikes (as a mastered
    // reference acapella has them shaved), never more than 6 dB below the -1 dBFS ceiling
    float minG = 1.0f; int limited = 0;
    {
        const float tgt = std::isfinite (targetLufs) ? targetLufs : inLufs;
        buf.applyGain (dbToGain (tgt - integratedLoudness (buf.getArrayOfReadPointers(), C, N, fsD)));
    }
    float peakDb = 0.0f;
    const float crestNow = monoCrest (buf, fsD, &peakDb);
    const float want = refCrestDb + (1.0f - amount) * std::max (0.0f, crestNow - refCrestDb);
    float ceilingDb = kLimiterCeilingDb;
    if (crestNow > want + 0.2f) ceilingDb = clampv (peakDb - (crestNow - want), kLimiterCeilingDb - 6.0f, kLimiterCeilingDb);
    normaliseAndLimit (buf, fsD, std::numeric_limits<float>::quiet_NaN(), minG, limited, ceilingDb);
    if (report != nullptr)
        *report = "Reference dynamics: crest " + juce::String (before, 1) + " -> " + juce::String (monoCrest (buf, fsD), 1)
                  + " dB (reference " + juce::String (refCrestDb, 1) + "), compression amount " + juce::String (s * 100.0f, 0)
                  + " %, peak ceiling " + juce::String (ceilingDb, 1) + " dBFS, limiter max " + juce::String (gainToDb (minG), 1) + " dB";
}
} // namespace revoice

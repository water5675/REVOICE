#include "ReferenceProfile.h"
#include "Resampler.h"
#include "PitchTracker.h"
#include "Leveler.h"
#include <juce_dsp/juce_dsp.h>

namespace revoice
{
const float* ReferenceProfile::bandCentres()
{
    static const float c[kBands] = { 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000,
                                     2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000 };
    return c;
}

bool ReferenceProfile::targetAt (float hz, float& db) const noexcept
{
    const float* c = bandCentres();
    if (hz <= c[0]) { db = curveDb[0]; return valid[0]; }
    if (hz >= c[kBands - 1]) { db = curveDb[kBands - 1]; return valid[kBands - 1]; }
    for (int i = 1; i < kBands; ++i)
        if (hz <= c[i])
        {
            const float t = std::log (hz / c[i - 1]) / std::log (c[i] / c[i - 1]);
            db = curveDb[(size_t) i - 1] + t * (curveDb[(size_t) i] - curveDb[(size_t) i - 1]);
            return valid[(size_t) i - 1] && valid[(size_t) i];
        }
    return false;
}

std::shared_ptr<const ReferenceProfile> ReferenceProfile::analyse (const juce::AudioBuffer<float>& audio, double fsD, const juce::String& name)
{
    auto p = std::make_shared<ReferenceProfile>();
    p->name = name;
    const int fs = (int) std::lround (fsD);
    const int nIn = std::min (audio.getNumSamples(), fs * 180);                // first 3 minutes are plenty
    if (nIn < fs) return nullptr;
    std::vector<float> mono ((size_t) nIn, 0.0f);
    for (int c = 0; c < audio.getNumChannels(); ++c)
        juce::FloatVectorOperations::addWithMultiply (mono.data(), audio.getReadPointer (c), 1.0f / (float) audio.getNumChannels(), nIn);
    auto x = resampleOffline (mono.data(), nIn, fs, kInternalRate);
    const int n = (int) x.size();
    {
        const float* ch[] = { x.data() };
        p->lufs = integratedLoudness (ch, 1, n, kInternalRate);
    }

    // ---- long-term spectrum on active frames (4096-point, 75 % overlap)
    constexpr int order = 12, N = 1 << order, hop = N / 4, B = N / 2 + 1;
    juce::dsp::FFT fft (order);
    std::vector<float> win ((size_t) N), buf ((size_t) N * 2);
    for (int i = 0; i < N; ++i) win[(size_t) i] = 0.5f - 0.5f * std::cos (2.0f * kPi * (float) i / (float) N);
    std::vector<std::vector<float>> frames;
    std::vector<float> frameDb;
    for (int s = 0; s + N <= n; s += hop)
    {
        for (int i = 0; i < N; ++i) buf[(size_t) i] = x[(size_t) (s + i)] * win[(size_t) i];
        std::fill (buf.begin() + N, buf.end(), 0.0f);
        fft.performFrequencyOnlyForwardTransform (buf.data(), true);
        std::vector<float> pw ((size_t) B);
        double tot = 0.0;
        for (int k = 0; k < B; ++k) { pw[(size_t) k] = buf[(size_t) k] * buf[(size_t) k]; tot += pw[(size_t) k]; }
        frames.push_back (std::move (pw));
        frameDb.push_back (powToDb ((float) tot, -200.0f));
    }
    if (frames.empty()) return nullptr;
    const float fmax = *std::max_element (frameDb.begin(), frameDb.end());
    std::vector<double> lt ((size_t) B, 0.0); int cnt = 0;
    for (size_t f = 0; f < frames.size(); ++f)
        if (frameDb[f] > fmax - 35.0f) { for (int k = 0; k < B; ++k) lt[(size_t) k] += frames[f][(size_t) k]; ++cnt; }
    const float binHz = (float) kInternalRate / (float) N;
    const float* c = bandCentres();
    std::array<float, kBands> band {};
    for (int b = 0; b < kBands; ++b)
    {
        const int k0 = std::max (1, (int) (c[b] / std::pow (2.0f, 1.0f / 6.0f) / binHz)), k1 = std::max (k0 + 1, (int) (c[b] * std::pow (2.0f, 1.0f / 6.0f) / binHz));
        double s = 0.0; for (int k = k0; k < k1 && k < B; ++k) s += lt[(size_t) k];
        band[(size_t) b] = powToDb ((float) (s / (k1 - k0) / std::max (1, cnt)), -200.0f);
    }
    float ref = 0.0f; int rc = 0;
    for (int b = 0; b < kBands; ++b) if (c[b] >= 500.0f && c[b] <= 2000.0f) { ref += band[(size_t) b]; ++rc; }
    ref /= (float) std::max (1, rc);
    for (int b = 0; b < kBands; ++b) p->curveDb[(size_t) b] = band[(size_t) b] - ref;
    // content check: high bands more than 40 dB below the 1-4 kHz level are codec low-pass / empty
    float upper = -200.0f;
    for (int b = 0; b < kBands; ++b) if (c[b] >= 1000.0f && c[b] <= 4000.0f) upper = std::max (upper, p->curveDb[(size_t) b]);
    for (int b = 0; b < kBands; ++b) p->valid[(size_t) b] = ! (c[b] > 6000.0f && p->curveDb[(size_t) b] < upper - 40.0f);

    // ---- sibilance peaks (1024-point frames): 5-10 kHz vs 1-4 kHz energy, 95th percentile on active frames
    {
        juce::dsp::FFT f2 (10);
        constexpr int M = 1024;
        std::vector<float> b2 ((size_t) M * 2), w2 ((size_t) M), ratios, eDb;
        for (int i = 0; i < M; ++i) w2[(size_t) i] = 0.5f - 0.5f * std::cos (2.0f * kPi * (float) i / (float) M);
        const float bh = (float) kInternalRate / (float) M;
        for (int s = 0; s + M <= n; s += M / 4)
        {
            for (int i = 0; i < M; ++i) b2[(size_t) i] = x[(size_t) (s + i)] * w2[(size_t) i];
            std::fill (b2.begin() + M, b2.end(), 0.0f);
            f2.performFrequencyOnlyForwardTransform (b2.data(), true);
            double sib = 0, body = 0, tot = 0;
            for (int k = 0; k <= M / 2; ++k)
            {
                const double pwr = (double) b2[(size_t) k] * b2[(size_t) k]; const float hz = (float) k * bh;
                tot += pwr; if (hz >= 5000 && hz <= 10000) sib += pwr; if (hz >= 1000 && hz <= 4000) body += pwr;
            }
            ratios.push_back (powToDb ((float) sib, -200.0f) - powToDb ((float) body, -200.0f));
            eDb.push_back (powToDb ((float) tot, -200.0f));
        }
        const float emax = eDb.empty() ? 0.0f : *std::max_element (eDb.begin(), eDb.end());
        std::vector<float> act;
        for (size_t i = 0; i < ratios.size(); ++i) if (eDb[i] > emax - 35.0f) act.push_back (ratios[i]);
        if (! act.empty()) { std::sort (act.begin(), act.end()); p->sibP95 = act[(size_t) (act.size() * 95 / 100)]; }
    }

    // ---- median f0 and crest factor
    {
        PitchTracker pt; pt.prepare();
        std::vector<float> f0s;
        for (int s = 0; s + 512 <= n; s += 512)
        {
            pt.push (x.data() + s, 512);
            const auto r = pt.analyse();
            if (r.voiced && r.f0 > 60.0f) f0s.push_back (r.f0);
        }
        if (! f0s.empty()) { std::nth_element (f0s.begin(), f0s.begin() + (long) f0s.size() / 2, f0s.end()); p->f0 = f0s[f0s.size() / 2]; }
    }
    p->crestDb = crestFactorDb (x.data(), n, kInternalRate);
    return p;
}

juce::var ReferenceProfile::toVar() const
{
    auto* o = new juce::DynamicObject();
    juce::Array<juce::var> cv, vv;
    for (int b = 0; b < kBands; ++b) { cv.add (curveDb[(size_t) b]); vv.add (valid[(size_t) b]); }
    o->setProperty ("curve", cv); o->setProperty ("valid", vv);
    o->setProperty ("f0", f0); o->setProperty ("sibP95", sibP95); o->setProperty ("crest", crestDb); o->setProperty ("lufs", lufs);
    o->setProperty ("name", name);
    return juce::var (o);
}

std::shared_ptr<const ReferenceProfile> ReferenceProfile::fromVar (const juce::var& v)
{
    auto* cv = v.getProperty ("curve", juce::var()).getArray();
    auto* vv = v.getProperty ("valid", juce::var()).getArray();
    if (cv == nullptr || vv == nullptr || cv->size() != kBands || vv->size() != kBands) return nullptr;
    auto p = std::make_shared<ReferenceProfile>();
    for (int b = 0; b < kBands; ++b) { p->curveDb[(size_t) b] = (float) (double) (*cv)[b]; p->valid[(size_t) b] = (bool) (*vv)[b]; }
    p->f0 = (float) (double) v.getProperty ("f0", 0.0); p->sibP95 = (float) (double) v.getProperty ("sibP95", 0.0);
    p->crestDb = (float) (double) v.getProperty ("crest", 12.0); p->lufs = (float) (double) v.getProperty ("lufs", -14.0);
    p->name = v.getProperty ("name", "").toString();
    return p;
}
} // namespace revoice

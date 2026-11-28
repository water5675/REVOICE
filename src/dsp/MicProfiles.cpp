#include "MicProfiles.h"
#include <juce_dsp/juce_dsp.h>

namespace revoice
{
const juce::StringArray& micProfileNames()
{
    static const juce::StringArray names { "Transparent", "Modern Condenser", "Warm Tube", "Vintage Studio",
                                           "Broadcast Dynamic", "Custom (measured CSV)" };
    return names;
}

std::vector<CurvePoint> builtinMicCurve (MicProfile p)
{
    switch (p)
    {
        case MicProfile::ModernCondenser:
            return { {20,-3}, {40,-0.5f}, {80,0}, {1000,0}, {3000,1}, {5000,2.5f}, {8000,3}, {10000,2.5f}, {12000,2.5f}, {16000,1.5f}, {20000,-1} };
        case MicProfile::WarmTube:
            return { {20,-1}, {100,1}, {200,1.5f}, {500,0.5f}, {1000,0}, {3000,0}, {6000,-0.5f}, {10000,-1.5f}, {15000,-3}, {20000,-5} };
        case MicProfile::VintageStudio:
            return { {20,-2}, {80,1}, {150,2}, {300,1}, {1000,0}, {2000,1}, {3500,1}, {6000,0}, {9000,-2}, {12000,-4}, {16000,-7}, {20000,-10} };
        case MicProfile::BroadcastDynamic:
            return { {20,-8}, {50,-3}, {100,0}, {200,1.5f}, {400,0.5f}, {1000,0}, {2500,1}, {4000,3}, {6000,3.5f}, {8000,1}, {10000,-2}, {14000,-7}, {20000,-14} };
        case MicProfile::Transparent:
        case MicProfile::CustomCsv:
        case MicProfile::NumProfiles:
        default: return {};
    }
}

std::vector<CurvePoint> parseResponseCsv (const juce::String& text)
{
    std::vector<CurvePoint> pts;
    for (auto line : juce::StringArray::fromLines (text))
    {
        line = line.upToFirstOccurrenceOf ("#", false, false).trim();
        if (line.isEmpty()) continue;
        auto toks = juce::StringArray::fromTokens (line, ",;\t ", "\"");
        toks.removeEmptyStrings();
        if (toks.size() < 2) continue;
        if (! toks[0].containsOnly ("0123456789.eE+-")) continue;   // header line
        const float hz = toks[0].getFloatValue(), db = toks[1].getFloatValue();
        if (hz > 0.0f && std::isfinite (db)) pts.push_back ({ hz, db });
    }
    std::sort (pts.begin(), pts.end(), [] (auto& a, auto& b) { return a.hz < b.hz; });
    if (pts.size() < 2) pts.clear();
    return pts;
}

static float interpCurve (const std::vector<CurvePoint>& c, float hz)
{
    if (c.empty()) return 0.0f;
    if (hz <= c.front().hz) return c.front().db;
    if (hz >= c.back().hz) return c.back().db;
    for (size_t i = 1; i < c.size(); ++i)
        if (hz <= c[i].hz)
        {
            const float t = (std::log (hz) - std::log (c[i - 1].hz)) / (std::log (c[i].hz) - std::log (c[i - 1].hz));
            return c[i - 1].db + t * (c[i].db - c[i - 1].db);
        }
    return c.back().db;
}

std::vector<float> designMinPhaseFir (const std::vector<CurvePoint>& curve, int taps)
{
    if (curve.empty()) return { 1.0f };
    constexpr int order = 13, N = 1 << order;   // 8192-point design grid
    juce::dsp::FFT fft (order);
    using C = juce::dsp::Complex<float>;
    std::vector<C> a ((size_t) N), b ((size_t) N);
    const float ref = interpCurve (curve, 1000.0f);
    for (int k = 0; k <= N / 2; ++k)
    {
        const float hz = std::max (1.0f, (float) k * (float) kInternalRate / (float) N);
        const float db = clampv (interpCurve (curve, hz) - ref, -40.0f, 24.0f);
        const float logMag = db * 0.11512925f;   // ln(10)/20
        a[(size_t) k] = C (logMag, 0.0f);
        if (k > 0 && k < N / 2) a[(size_t) (N - k)] = C (logMag, 0.0f);
    }
    // real cepstrum
    fft.perform (a.data(), b.data(), true);
    float scale = 1.0f;
    {   // detect inverse scaling of this FFT back-end
        std::vector<C> t ((size_t) N, C (0, 0)), u ((size_t) N);
        t[0] = C (1, 0);
        fft.perform (t.data(), u.data(), true);
        scale = std::abs (u[0].real()) > 1e-12f ? (1.0f / (float) N) / u[0].real() : 1.0f;
    }
    for (auto& v : b) v *= scale;
    // fold to minimum phase
    for (int n = 0; n < N; ++n)
    {
        float w = 0.0f;
        if (n == 0 || n == N / 2) w = 1.0f;
        else if (n < N / 2) w = 2.0f;
        a[(size_t) n] = C (b[(size_t) n].real() * w, 0.0f);
    }
    fft.perform (a.data(), b.data(), false);
    for (auto& v : b) v = std::exp (v);
    fft.perform (b.data(), a.data(), true);
    std::vector<float> h ((size_t) taps);
    for (int n = 0; n < taps; ++n)
    {
        float v = a[(size_t) n].real() * scale;
        const int fadeStart = taps * 3 / 4;
        if (n >= fadeStart) v *= 0.5f + 0.5f * std::cos (kPi * (float) (n - fadeStart) / (float) (taps - fadeStart));
        h[(size_t) n] = v;
    }
    return h;
}

void MicProfileProcessor::prepare (int maxBlock)
{
    histA.assign ((size_t) (1024 + maxBlock), 0.0f);
    histB.assign ((size_t) (1024 + maxBlock), 0.0f);
    tmpA.assign ((size_t) maxBlock, 0.0f);
    tmpB.assign ((size_t) maxBlock, 0.0f);
    irA = { 1.0f }; irB = { 1.0f }; useA = true; current = 0; crossfade = false;
    reset();
}

void MicProfileProcessor::reset()
{
    std::fill (histA.begin(), histA.end(), 0.0f);
    std::fill (histB.begin(), histB.end(), 0.0f);
    dcX = dcY = 0.0f;
}

void MicProfileProcessor::setCustomCurve (const std::vector<CurvePoint>& pts)
{
    std::lock_guard<std::mutex> l (customLock);
    custom = pts;
    customVersion.fetch_add (1);
}

void MicProfileProcessor::update (int idx)
{
    const bool customChanged = idx == (int) MicProfile::CustomCsv && customVersion.load() != usedCustomVersion;
    if (idx == current && ! customChanged) return;
    std::vector<CurvePoint> curve;
    if (idx == (int) MicProfile::CustomCsv)
    {
        std::lock_guard<std::mutex> l (customLock);
        curve = custom;
        usedCustomVersion = customVersion.load();
    }
    else curve = builtinMicCurve ((MicProfile) idx);

    auto& target = useA ? irB : irA;     // design into the inactive slot
    target = designMinPhaseFir (curve);
    auto& h = useA ? histB : histA;
    std::fill (h.begin(), h.end(), 0.0f);
    // prime the new filter's history with the active one so the crossfade is seamless
    const auto& oldH = useA ? histA : histB;
    std::copy (oldH.begin(), oldH.end(), h.begin());
    useA = ! useA;
    crossfade = true;
    saturation = (idx == (int) MicProfile::WarmTube);
    current = idx;
}

void MicProfileProcessor::runFir (const std::vector<float>& h, std::vector<float>& hist, const float* in, float* out, int n) noexcept
{
    const int T = (int) h.size();
    const int keep = 1023;
    std::copy (in, in + n, hist.begin() + keep);
    const float* base = hist.data() + keep;
    if (T == 1) { for (int i = 0; i < n; ++i) out[i] = h[0] * base[i]; }
    else
        for (int i = 0; i < n; ++i)
        {
            float acc = 0.0f;
            const float* xp = base + i;
            for (int k = 0; k < T; ++k) acc += h[(size_t) k] * xp[-k];
            out[i] = acc;
        }
    std::copy (hist.begin() + n, hist.begin() + n + keep, hist.begin());
}

void MicProfileProcessor::process (const float* in, float* out, int n) noexcept
{
    auto& hNew = useA ? irA : irB; auto& histNew = useA ? histA : histB;
    if (crossfade)
    {
        auto& hOld = useA ? irB : irA; auto& histOld = useA ? histB : histA;
        runFir (hOld, histOld, in, tmpA.data(), n);
        runFir (hNew, histNew, in, tmpB.data(), n);
        for (int i = 0; i < n; ++i) { const float t = (float) (i + 1) / (float) n; out[i] = tmpA[(size_t) i] + t * (tmpB[(size_t) i] - tmpA[(size_t) i]); }
        crossfade = false;
        // keep the inactive history in sync for future switches
        std::copy (histNew.begin(), histNew.end(), histOld.begin());
    }
    else runFir (hNew, histNew, in, out, n);

    if (saturation)
    {
        // gentle asymmetric (2nd-harmonic) saturation + DC blocker: "Warm Tube" character approximation
        for (int i = 0; i < n; ++i)
        {
            const float x = out[i];
            const float y = x + 0.06f * x * x - 0.02f * x * x * x;
            const float yy = y - dcX + 0.9995f * dcY;
            dcX = y; dcY = yy;
            out[i] = yy;
        }
    }
}
} // namespace revoice

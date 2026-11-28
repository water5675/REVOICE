#include "VocalChain.h"

namespace revoice
{
namespace
{
    struct Layout { int H, Dc, Dd, Dr, Ds, specOrder, specHop; bool recOk; };

    Layout computeLayout (bool offline)
    {
        Layout l {};
        int hop = 0, lat = 0;
        if (DeepFilterStream::peekConfig (hop, lat)) { l.H = hop; l.Dd = lat; }
        else { l.H = 512; l.Dd = 0; }
        l.Dc = offline ? 2048 : 128;
        int fft = 0, rhop = 0;
        l.recOk = RevoiceModel::peekConfig (fft, rhop) && (l.H % rhop == 0);
        l.Dr = l.recOk ? fft - rhop : 0;
        l.specOrder = offline ? 11 : 9;
        l.specHop = offline ? l.H / 2 : l.H / 4;
        l.Ds = (1 << l.specOrder) - l.specHop;
        return l;
    }
}

int VocalChain::predictLatency (bool offline)
{
    const auto l = computeLayout (offline);
    return l.Dc + std::max (l.Dd, l.Dr) + l.Ds + kLimiterLookahead;
}

int VocalChain::predictBlockSize() { return computeLayout (false).H; }

void VocalChain::prepare (const ChainConfig& c, juce::String& statusText)
{
    cfg = c;
    const auto l = computeLayout (cfg.offline);
    H = l.H;
    juce::StringArray notes;

    Declipper::Config dc;
    if (cfg.offline) { dc.lookahead = l.Dc; dc.leftContext = 2048; dc.arOrder = 32; dc.maxRun = 512; }
    else { dc.lookahead = l.Dc; dc.leftContext = 512; dc.arOrder = 24; dc.maxRun = 120; }
    declip.prepare (dc, H);

    status.dfnReady = false;
    if (cfg.loadDfn && l.Dd > 0)
    {
        juce::String s;
        status.dfnReady = dfn.init (cfg.preferGpu, s);
        notes.add (s);
    }
    else notes.add ("DeepFilterNet3 model not installed - Noise Removal disabled");

    status.reconModelReady = false;
    if (cfg.loadRevoiceModel && l.recOk)
    {
        juce::String s;
        status.reconModelReady = recon.init (cfg.preferGpu, s);
        if (status.reconModelReady && recon.getLatency() != l.Dr) status.reconModelReady = false;
        notes.add (s);
    }

    ND = std::max (l.Dd, status.reconModelReady.load() ? l.Dr : 0);
    // keep latency identical whether or not models loaded successfully (stable PDC)
    ND = std::max (ND, std::max (l.Dd, l.Dr));
    refDelay.prepare (ND, H);
    dfnPad.prepare (ND - l.Dd, H);
    recPad.prepare (ND - l.Dr, H);
    extDelay.prepare (l.Dc + ND, H);

    pitchRef.prepare(); pitchDfn.prepare(); pitchRec.prepare();
    level.prepare (H); breath.prepare (H); artDfn.prepare (H); artRec.prepare (H);
    spectral.prepare (l.specOrder, l.specHop);
    mic.prepare (H);

    for (auto* v : { &xd, &ref, &xn, &xr, &xe, &yDfn, &y, &ys }) v->assign ((size_t) H, 0.0f);
    totalLatency = l.Dc + ND + l.Ds + kLimiterLookahead;
    leveler.prepare (H);
    exHp1 = Biquad::highpass (kInternalRate, 2500, 0.707); exHp2 = exHp1;
    exLp1 = Biquad::lowpass (kInternalRate, 7000, 0.707); exLp2 = exLp1;
    exOut1 = Biquad::highpass (kInternalRate, 7000, 0.707); exOut2 = exOut1;
    aEx = onePoleCoeff (0.5f, (float) kInternalRate);
    statusText = notes.joinIntoString ("; ");
    reset();
}

void VocalChain::reset()
{
    declip.reset(); dfn.reset(); recon.reset();
    refDelay.reset(); dfnPad.reset(); recPad.reset(); extDelay.reset();
    pitchRef.reset(); pitchDfn.reset(); pitchRec.reset();
    level.reset(); breath.reset(); artDfn.reset(); artRec.reset();
    spectral.reset(); mic.reset(); leveler.reset();
    for (auto* b : { &exHp1, &exHp2, &exLp1, &exLp2, &exOut1, &exOut2 }) b->reset();
    exMidMs = exGenMs = 0.0f;
}

void VocalChain::process (const float* in, float* out, int n, const float* externalRecon) noexcept
{
    jassert (n == H);
    const ChainParams p = params;

    // ---- 1. De-Clipping (LSAR)
    declip.setAmount (p.deClip);
    declip.process (in, xd.data(), n);

    // ---- 2. aligned reference and neural branches
    refDelay.process (xd.data(), ref.data(), n);
    const bool dfnOk = status.dfnReady.load (std::memory_order_relaxed);
    if (dfnOk)
    {
        if (! dfn.processHop (xd.data(), xn.data()) || ! allFinite (xn.data(), n))
        {
            status.inferenceErrors.fetch_add (1, std::memory_order_relaxed);
            std::fill (xn.begin(), xn.end(), 0.0f);
        }
        dfnPad.process (xn.data(), xn.data(), n);
    }
    const float* rsrc = nullptr;
    if (externalRecon != nullptr)
    {
        extDelay.process (externalRecon, xe.data(), n);
        rsrc = xe.data();
    }
    else if (status.reconModelReady.load (std::memory_order_relaxed))
    {
        if (! recon.process (xd.data(), xr.data(), n)) status.inferenceErrors.fetch_add (1, std::memory_order_relaxed);
        recPad.process (xr.data(), xr.data(), n);
        rsrc = xr.data();
    }

    // ---- 3. analysis of the (declipped) input
    pitchRef.push (ref.data(), n);
    const auto pr = pitchRef.analyse();
    level.update (ref.data(), n, pr.voiced);
    const float bp = breath.process (ref.data(), n, pr, level);
    status.breath = bp;

    // Noise Removal: (1-x)^2 of the original leaks back (0 % = untouched, 100 % = full DFN output).
    // Breath Preservation caps the suppression on detected breaths at about -6 dB.
    const float lim = (1.0f - p.noiseRemoval) * (1.0f - p.noiseRemoval);
    const float limEff = std::max (lim, p.breath * bp * 0.5f);

    // ---- 4. DFN path + artifact fallback
    float fbDfn = 0.0f;
    if (dfnOk)
    {
        for (int i = 0; i < n; ++i) yDfn[(size_t) i] = xn[(size_t) i] + limEff * (ref[(size_t) i] - xn[(size_t) i]);
        pitchDfn.push (yDfn.data(), n);
        fbDfn = artDfn.process (ref.data(), yDfn.data(), n, pr, pitchDfn.analyse(), level);
        for (int i = 0; i < n; ++i) yDfn[(size_t) i] += fbDfn * (ref[(size_t) i] - yDfn[(size_t) i]);
    }
    else std::copy (ref.begin(), ref.end(), yDfn.begin());

    // ---- 5. AI Reconstruction (REVOICE model or Deep Restore result) + artifact fallback to the DFN path
    float fbRec = 0.0f;
    if (rsrc != nullptr && p.aiRecon > 0.0f)
    {
        for (int i = 0; i < n; ++i) y[(size_t) i] = rsrc[i] + limEff * (ref[(size_t) i] - rsrc[i]);
        pitchRec.push (y.data(), n);
        fbRec = artRec.process (ref.data(), y.data(), n, pr, pitchRec.analyse(), level);
        const float w = p.aiRecon * (1.0f - fbRec);
        for (int i = 0; i < n; ++i) y[(size_t) i] = yDfn[(size_t) i] + w * (y[(size_t) i] - yDfn[(size_t) i]);
    }
    else std::copy (yDfn.begin(), yDfn.end(), y.begin());
    status.fallback = std::max (fbDfn, fbRec);

    // ---- 5b. air exciter (part of Vocal Detail): ~-20 dB of harmonics above 7 kHz.
    //          Runs BEFORE the spectral stage so the de-esser (De-Harsh) also controls what it adds.
    if (p.detail > 0.0f)
        for (int i = 0; i < n; ++i)
        {
            const float v = y[(size_t) i];
            const float band = exLp2.process (exLp1.process (exHp2.process (exHp1.process (v))));
            const float gen = exOut2.process (exOut1.process (std::tanh (band * 4.0f) * 0.25f));
            exMidMs = aEx * exMidMs + (1.0f - aEx) * v * v;
            exGenMs = aEx * exGenMs + (1.0f - aEx) * gen * gen;
            const float norm = std::sqrt (exMidMs / (exGenMs + 1e-12f));
            y[(size_t) i] = v + p.detail * 0.1f * std::min (norm, 30.0f) * gen;
        }

    // ---- 6. spectral DSP stage (guarded against the aligned reference)
    SpectralVocalProcessor::Params sp;
    sp.deReverb = p.deReverb; sp.deHarsh = p.deHarsh; sp.detail = p.detail; sp.harmonic = p.harmonic;
    // stronger reconstruction lets the neural stages move further from the noisy input (pitch/artifact checks stay on)
    sp.identity = p.identity * (p.strength >= 2 ? 0.35f : p.strength == 1 ? 0.6f : 1.0f);
    sp.identityGuard = dfnOk || rsrc != nullptr;
    sp.refMatch = p.refMatch; sp.reference = p.reference;
    spectral.setParams (sp);
    spectral.process (y.data(), ref.data(), ys.data(), n, pr);

    // ---- 8. microphone profile
    mic.update (p.micProfile);
    mic.process (ys.data(), out, n);

    // ---- 9. Leveler (live). Offline renders use the look-ahead version after the render instead,
    //         but the limiter delay is always present so latency never changes.
    leveler.process (out, n, cfg.offline ? 0.0f : p.leveler);
}
} // namespace revoice

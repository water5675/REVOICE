#include "SpectralVocalProcessor.h"
#include <array>

namespace revoice
{
/** Long-term spectrum of a clear, present studio vocal relative to the 0.5-2 kHz level (dB). */
static float clearVocalTarget (float f) noexcept
{
    static const float pts[][2] = { { 80, -4 }, { 120, -1 }, { 200, 0 }, { 300, -1 }, { 500, 0 }, { 2000, 0 }, { 3000, -3 }, { 4000, -5 },
                                    { 6000, -8 }, { 8000, -11 }, { 10000, -14 }, { 12000, -17 }, { 16000, -24 }, { 20000, -32 } };
    constexpr int n = (int) (sizeof (pts) / sizeof (pts[0]));
    if (f <= pts[0][0]) return pts[0][1];
    for (int i = 1; i < n; ++i)
        if (f <= pts[i][0])
        {
            const float t = std::log (f / pts[i - 1][0]) / std::log (pts[i][0] / pts[i - 1][0]);
            return pts[i - 1][1] + t * (pts[i][1] - pts[i - 1][1]);
        }
    return pts[n - 1][1];
}

static float smoothWindow (float f, float a, float b, float c, float d) noexcept
{
    // 0 below a, raised-cosine rise to 1 at b, 1 until c, fall to 0 at d
    if (f <= a || f >= d) return 0.0f;
    if (f < b) return 0.5f - 0.5f * std::cos (kPi * (f - a) / (b - a));
    if (f <= c) return 1.0f;
    return 0.5f + 0.5f * std::cos (kPi * (f - c) / (d - c));
}

void SpectralVocalProcessor::prepare (int fftOrder, int hop)
{
    N = 1 << fftOrder; R = hop; B = N / 2 + 1;
    frameRate = (float) kInternalRate / (float) R;
    binHz = (float) kInternalRate / (float) N;
    anaMain.prepare (fftOrder, R);
    anaRef.prepare (fftOrder, R);
    syn.prepare (fftOrder, R);

    Y.assign ((size_t) B, {}); X.assign ((size_t) B, {}); Ysrc.assign ((size_t) B, {});
    P.assign ((size_t) B, 0.0f); Pr.assign ((size_t) B, 0.0f); S.assign ((size_t) B, 0.0f);
    gRev.assign ((size_t) B, 1.0f); harshRed.assign ((size_t) B, 0.0f);
    Ldb.assign ((size_t) B, 0.0f); prefix.assign ((size_t) B + 1, 0.0f);
    hopOut.assign ((size_t) R, 0.0f);

    lateFrames = std::max (1, (int) std::lround (0.05f * frameRate));
    histFrames = lateFrames + 1;
    sHist.assign ((size_t) histFrames * (size_t) B, 0.0f);

    // ---- 1/3-octave bands (merged so every band owns at least one bin)
    std::vector<float> edges { 0.0f };
    for (int i = 0;; ++i) { const float e = 50.0f * std::pow (2.0f, (float) i / 3.0f); if (e >= 24000.0f) break; edges.push_back (e); }
    edges.push_back (24001.0f);
    bandStart.clear(); bandEnd.clear(); bandCenter.clear();
    int prevIdx = -1;
    for (int k = 0; k < B; ++k)
    {
        const float f = (float) k * binHz;
        const int idx = (int) (std::upper_bound (edges.begin(), edges.end(), f) - edges.begin()) - 1;
        if (idx != prevIdx) { bandStart.push_back (k); bandEnd.push_back (k + 1); prevIdx = idx; }
        else bandEnd.back() = k + 1;
    }
    nb = (int) bandStart.size();
    for (int b = 0; b < nb; ++b)
    {
        const float f0 = std::max (20.0f, (float) bandStart[(size_t) b] * binHz);
        const float f1 = std::max (f0 + 1.0f, (float) (bandEnd[(size_t) b] - 1) * binHz);
        bandCenter.push_back (std::sqrt (f0 * f1));
    }
    binB0.assign ((size_t) B, 0); binW.assign ((size_t) B, 0.0f);
    for (int k = 0; k < B; ++k)
    {
        const float f = std::max (20.0f, (float) k * binHz);
        int b0 = 0;
        while (b0 + 1 < nb && bandCenter[(size_t) b0 + 1] <= f) ++b0;
        float w = 0.0f;
        if (b0 + 1 < nb && f > bandCenter[(size_t) b0])
            w = (std::log (f) - std::log (bandCenter[(size_t) b0])) / (std::log (bandCenter[(size_t) b0 + 1]) - std::log (bandCenter[(size_t) b0]));
        binB0[(size_t) k] = b0; binW[(size_t) k] = clampv (w, 0.0f, 1.0f);
    }
    bandMain.assign ((size_t) nb, -120.0f); bandRef.assign ((size_t) nb, -120.0f);
    refFloor.assign ((size_t) nb, -120.0f); ltMain.assign ((size_t) nb, -120.0f); ltRef.assign ((size_t) nb, -120.0f);
    detailGain.assign ((size_t) nb, 0.0f); idCorr.assign ((size_t) nb, 0.0f); tmpBand.assign ((size_t) nb, 0.0f);
    refFloorT.assign ((size_t) nb, MinTracker());
    accMain.assign ((size_t) nb, 0.0); accRef.assign ((size_t) nb, 0.0);
    for (auto& t : refFloorT) t.prepare (std::max (1, (int) (frameRate * 0.19f)), 8, -60.0f);

    aPsd = onePoleCoeff (0.006f, frameRate);
    aRev = onePoleCoeff (0.004f, frameRate);
    aHarshAtt = onePoleCoeff (0.003f, frameRate);
    aHarshRel = onePoleCoeff (0.06f, frameRate);
    aSib = onePoleCoeff (0.06f, frameRate);
    aDetail = onePoleCoeff (1.0f, frameRate);
    aLt = onePoleCoeff (4.0f, frameRate);
    aHarshLt = onePoleCoeff (3.0f, frameRate);
    aIdAtt = onePoleCoeff (0.01f, frameRate);
    aIdRel = onePoleCoeff (0.05f, frameRate);
    aF0 = onePoleCoeff (3.0f, frameRate);

    decayDb.assign ((size_t) std::max (8, (int) frameRate), 0.0f);
    t60Cands.assign (15, 0.5f);
    reset();
}

void SpectralVocalProcessor::reset()
{
    anaMain.reset(); anaRef.reset(); syn.reset();
    std::fill (S.begin(), S.end(), 0.0f);
    std::fill (gRev.begin(), gRev.end(), 1.0f);
    std::fill (harshRed.begin(), harshRed.end(), 0.0f);
    std::fill (sHist.begin(), sHist.end(), 0.0f);
    std::fill (ltMain.begin(), ltMain.end(), -120.0f);
    std::fill (ltRef.begin(), ltRef.end(), -120.0f);
    std::fill (detailGain.begin(), detailGain.end(), 0.0f);
    std::fill (idCorr.begin(), idCorr.end(), 0.0f);
    for (auto& t : refFloorT) t.prepare (std::max (1, (int) (frameRate * 0.19f)), 8, -60.0f);
    histPos = 0; harshLtInit = false; harshLt = 0.0f; sibRed = 0.0f;
    prevDb = -120.0f; decayLen = 0; t60CandPos = 0; t60CandCount = 0; t60 = 0.5f;
    cutoffHz = 24000.0f; cutoffUpdateCounter = 0; cutoffBin = B; bweActive = false; bwePhase = 0.0;
    activeFrames = 0;
    std::fill (accMain.begin(), accMain.end(), 0.0); std::fill (accRef.begin(), accRef.end(), 0.0);
    accHarsh = 0.0; accFrames = 0; accLogF0 = 0.0; accF0 = 0;
    frozen = false; snapDetail = false; logF0 = 0.0f; logF0Init = false;
}

SpectralVocalProcessor::AdaptiveState SpectralVocalProcessor::exportAdaptiveState() const
{
    AdaptiveState st;
    st.ltMain = ltMain; st.ltRef = ltRef;
    if (accFrames > 0)
        for (int b = 0; b < nb; ++b)
        {
            st.ltMain[(size_t) b] = powToDb ((float) (accMain[(size_t) b] / (double) accFrames), -120.0f);
            st.ltRef[(size_t) b]  = powToDb ((float) (accRef[(size_t) b] / (double) accFrames), -120.0f);
        }
    st.harshLt = accFrames > 0 ? (float) (accHarsh / (double) accFrames) : harshLt;
    st.t60 = t60.load();
    st.logF0 = accF0 > 0 ? (float) (accLogF0 / (double) accF0) : (logF0Init ? logF0 : 0.0f);
    st.valid = accFrames > (int64_t) (frameRate * 0.5f);
    return st;
}

void SpectralVocalProcessor::importAdaptiveState (const AdaptiveState& st, bool freeze)
{
    if (! st.valid || (int) st.ltMain.size() != nb) return;
    ltMain = st.ltMain; ltRef = st.ltRef;
    harshLt = st.harshLt; harshLtInit = true;
    t60 = st.t60;
    if (st.logF0 > 0.0f) { logF0 = st.logF0; logF0Init = true; }
    activeFrames = (int64_t) (frameRate * 10.0f);   // fully warmed up
    frozen = freeze; snapDetail = true;
    updateCutoff();
}

float SpectralVocalProcessor::refCurveAt (float hz, bool& ok) const noexcept
{
    float db = 0.0f;
    ok = params.reference != nullptr && params.reference->targetAt (hz, db);
    return db;
}

void SpectralVocalProcessor::process (const float* main, const float* ref, float* out, int n, const PitchTracker::Result& pitch) noexcept
{
    jassert (n % R == 0);
    for (int off = 0; off + R <= n; off += R)
    {
        anaMain.analyse (main + off, Y.data());
        anaRef.analyse (ref + off, X.data());
        processFrame (pitch);
        syn.synthesise (Y.data(), out + off);
    }
}

float SpectralVocalProcessor::bandToBin (const std::vector<float>& v, int k) const noexcept
{
    const int b0 = binB0[(size_t) k];
    const float w = binW[(size_t) k];
    const int b1 = std::min (nb - 1, b0 + 1);
    return v[(size_t) b0] + w * (v[(size_t) b1] - v[(size_t) b0]);
}

void SpectralVocalProcessor::updateT60 (float frameDb) noexcept
{
    const int maxLen = (int) decayDb.size();
    if (frameDb < prevDb + 0.3f && frameDb < decayStartDb + 0.5f && decayLen > 0 && decayLen < maxLen)
    {
        decayDb[(size_t) decayLen++] = frameDb;
    }
    else
    {
        const float dur = (float) decayLen / frameRate;
        if (decayLen > 3 && dur >= 0.08f && decayDb[0] - decayDb[(size_t) decayLen - 1] >= 10.0f && decayDb[0] > -70.0f)
        {
            double sx = 0, sy = 0, sxx = 0, sxy = 0;
            for (int i = 0; i < decayLen; ++i) { sx += i; sy += decayDb[(size_t) i]; sxx += (double) i * i; sxy += (double) i * decayDb[(size_t) i]; }
            const double den = decayLen * sxx - sx * sx;
            if (den > 0)
            {
                const double slopePerSec = (decayLen * sxy - sx * sy) / den * frameRate;
                if (slopePerSec < -1.0)
                {
                    const float T = (float) (-60.0 / slopePerSec);
                    if (T > 0.1f && T < 3.0f)
                    {
                        t60Cands[(size_t) t60CandPos] = T;
                        t60CandPos = (t60CandPos + 1) % (int) t60Cands.size();
                        t60CandCount = std::min (t60CandCount + 1, (int) t60Cands.size());
                        std::array<float, 15> tmp {};
                        for (int i = 0; i < t60CandCount; ++i) tmp[(size_t) i] = t60Cands[(size_t) i];
                        std::sort (tmp.begin(), tmp.begin() + t60CandCount);
                        t60 = clampv (tmp[(size_t) t60CandCount / 2], 0.2f, 1.6f);
                    }
                }
            }
        }
        // start a new candidate run if we are now falling
        decayLen = 0;
        if (frameDb < prevDb)
        {
            decayStartDb = prevDb;
            decayDb[0] = prevDb; decayDb[1] = frameDb; decayLen = 2;
        }
    }
    prevDb = frameDb;
}

void SpectralVocalProcessor::updateCutoff() noexcept
{
    float lref = 0.0f; int cnt = 0;
    for (int b = 0; b < nb; ++b)
        if (bandCenter[(size_t) b] >= 1000.0f && bandCenter[(size_t) b] <= 4000.0f) { lref += ltRef[(size_t) b]; ++cnt; }
    if (cnt == 0 || activeFrames < (int64_t) (frameRate * 1.5f)) { bweActive = false; cutoffHz = 24000.0f; return; }
    lref /= (float) cnt;
    int top = -1;
    for (int b = 0; b < nb; ++b)
        if (ltRef[(size_t) b] > lref - 35.0f) top = b;
    const float fc = top >= 0 ? (float) bandEnd[(size_t) top] * binHz : 24000.0f;
    if (! bweActive && fc < 15000.0f && fc > 2500.0f) bweActive = true;
    else if (bweActive && (fc > 16500.0f || fc <= 2500.0f)) bweActive = false;
    cutoffHz = bweActive ? fc : 24000.0f;
    cutoffBin = bweActive ? std::min (B - 1, (int) (fc / binHz)) : B;
}

void SpectralVocalProcessor::processFrame (const PitchTracker::Result& pitch) noexcept
{
    // ---------------- powers / bands
    double tot = 0.0;
    for (int k = 0; k < B; ++k) { P[(size_t) k] = std::norm (Y[(size_t) k]); Pr[(size_t) k] = std::norm (X[(size_t) k]); tot += P[(size_t) k]; }
    int activeBands = 0;
    for (int b = 0; b < nb; ++b)
    {
        double sm = 0, sr = 0;
        for (int k = bandStart[(size_t) b]; k < bandEnd[(size_t) b]; ++k) { sm += P[(size_t) k]; sr += Pr[(size_t) k]; }
        const float cntb = (float) (bandEnd[(size_t) b] - bandStart[(size_t) b]);
        bandMain[(size_t) b] = powToDb ((float) (sm / cntb), -120.0f);
        bandRef[(size_t) b]  = powToDb ((float) (sr / cntb), -120.0f);
        refFloor[(size_t) b] = refFloorT[(size_t) b].push (bandRef[(size_t) b]);
        if (bandMain[(size_t) b] > refFloor[(size_t) b] + 10.0f) ++activeBands;
    }
    const bool active = activeBands >= 3;
    if (active) ++activeFrames;
    const float frameDb = powToDb ((float) (tot / B), -120.0f);

    // ---------------- De-Reverb
    {
        const float T = t60.load (std::memory_order_relaxed);
        const float delta = 3.0f * std::log (10.0f) / T;
        const float decay = std::exp (-2.0f * delta * (float) lateFrames / frameRate);
        int latePos = histPos - lateFrames; if (latePos < 0) latePos += histFrames;
        const float* late = sHist.data() + (size_t) latePos * (size_t) B;
        float* cur = sHist.data() + (size_t) histPos * (size_t) B;
        const float amt = params.deReverb;
        const float gmin = dbToGain (-20.0f * amt);
        for (int k = 0; k < B; ++k)
        {
            S[(size_t) k] = aPsd * S[(size_t) k] + (1.0f - aPsd) * P[(size_t) k];
            float g = 1.0f;
            if (amt > 0.0f)
            {
                const float ratio = decay * late[k] / std::max (S[(size_t) k], 1e-14f);
                const float gw = std::max (1.0f - (1.0f + amt) * ratio, gmin);
                g = lerpf (1.0f, gw, amt);
            }
            gRev[(size_t) k] = aRev * gRev[(size_t) k] + (1.0f - aRev) * g;
            cur[k] = S[(size_t) k];
        }
        if (++histPos >= histFrames) histPos = 0;
        // light frequency smoothing of the gain to avoid isolated-bin artefacts
        float prev = gRev[0];
        for (int k = 1; k + 1 < B; ++k)
        {
            const float c = gRev[(size_t) k];
            gRev[(size_t) k] = 0.25f * prev + 0.5f * c + 0.25f * gRev[(size_t) k + 1];
            prev = c;
        }
        updateT60 (frameDb);
    }

    // ---------------- De-Harsh
    {
        const float amt = params.deHarsh;
        const ReferenceProfile* rp = params.reference;
        const float refAmt = rp != nullptr ? params.refMatch : 0.0f;
        if (amt > 0.0f || refAmt > 0.0f)
        {
            prefix[0] = 0.0f;
            for (int k = 0; k < B; ++k)
            {
                // analyse what will be heard: after de-reverb and the (slowly varying) Vocal Detail EQ
                Ldb[(size_t) k] = powToDb (P[(size_t) k] * gRev[(size_t) k] * gRev[(size_t) k], -120.0f) + bandToBin (detailGain, k);
                prefix[(size_t) k + 1] = prefix[(size_t) k] + Ldb[(size_t) k];
            }
            auto meanDb = [&](float f0, float f1)
            {
                const int k0 = clampv ((int) (f0 / binHz), 0, B - 1), k1 = clampv ((int) (f1 / binHz), k0 + 1, B);
                return (prefix[(size_t) k1] - prefix[(size_t) k0]) / (float) (k1 - k0);
            };
            const float hb = meanDb (2500.0f, 6000.0f) - meanDb (300.0f, 2000.0f);
            if (active)
            {
                if (! harshLtInit) { harshLt = hb; harshLtInit = true; }
                if (! frozen) harshLt = aHarshLt * harshLt + (1.0f - aHarshLt) * hb;
                accHarsh += hb;
            }
            const float extra = harshLtInit ? clampv ((hb - harshLt - 3.0f) * 0.6f, 0.0f, 6.0f) : 0.0f;
            // de-esser: sibilance (5-10 kHz) louder than the vocal body (1-4 kHz) minus 6 dB -> reduce, max 8 dB
            auto bandPowDb = [&](float f0, float f1)     // true band power (sum), not a mean of dB values
            {
                const int k0 = clampv ((int) (f0 / binHz), 0, B - 1), k1 = clampv ((int) (f1 / binHz), k0 + 1, B);
                double acc = 0.0;
                for (int k = k0; k < k1; ++k) acc += std::pow (10.0, Ldb[(size_t) k] * 0.1);
                return (float) (10.0 * std::log10 (acc + 1e-20));
            };
            // threshold: generic (sibilance 6 dB under the body) or the reference's own sibilance peaks - 1 dB
            const float sibThr = refAmt > 0.0f ? lerpf (-6.0f, rp->sibP95 - 1.0f, refAmt) : -6.0f;
            const float sibTarget = clampv ((bandPowDb (5000.0f, 10000.0f) - bandPowDb (1000.0f, 4000.0f) - sibThr) * 0.8f, 0.0f, 10.0f);
            sibRed = sibTarget > sibRed ? sibTarget : sibTarget + aSib * (sibRed - sibTarget);
            for (int k = 1; k < B; ++k)
            {
                const float f = (float) k * binHz;
                const float w1 = smoothWindow (f, 1500.0f, 2000.0f, 9000.0f, 12000.0f);
                float target = 0.0f;
                if (w1 > 0.0f)
                {
                    const int w = std::max (1, (int) std::lround ((float) k * 0.115f));
                    const int k0 = std::max (0, k - w), k1 = std::min (B, k + w + 1);
                    const float env = (prefix[(size_t) k1] - prefix[(size_t) k0]) / (float) (k1 - k0);
                    target = clampv ((Ldb[(size_t) k] - env - 2.5f) * 0.7f, 0.0f, 10.0f) * w1;
                }
                target += extra * smoothWindow (f, 2000.0f, 2500.0f, 7000.0f, 8500.0f);
                target *= amt;
                // the de-esser reaches full strength from ~40 % De-Harsh (resonance/harshness stay proportional)
                target += sibRed * std::max (refAmt, std::min (1.0f, amt * 2.5f)) * smoothWindow (f, 4200.0f, 5000.0f, 10000.0f, 11500.0f);
                const float c = target > harshRed[(size_t) k] ? aHarshAtt : aHarshRel;
                harshRed[(size_t) k] = target + c * (harshRed[(size_t) k] - target);
            }
        }
        else
            for (auto& v : harshRed) v *= aHarshRel;
    }

    // ---------------- long-term spectrum, Vocal Detail, cutoff detection
    {
        if (active)
        {
            ++accFrames;
            for (int b = 0; b < nb; ++b)
            {
                accMain[(size_t) b] += std::pow (10.0, 0.1 * bandMain[(size_t) b]);
                accRef[(size_t) b]  += std::pow (10.0, 0.1 * bandRef[(size_t) b]);
            }
            if (pitch.voiced && pitch.f0 > 60.0f)
            {
                const float lf = std::log (pitch.f0);
                accLogF0 += lf; ++accF0;
                if (! frozen) { logF0 = logF0Init ? aF0 * logF0 + (1.0f - aF0) * lf : lf; logF0Init = true; }
            }
        }
        if (active && ! frozen)
            for (int b = 0; b < nb; ++b)
            {
                ltMain[(size_t) b] = ltMain[(size_t) b] <= -119.0f ? bandMain[(size_t) b]
                                                                   : aLt * ltMain[(size_t) b] + (1.0f - aLt) * bandMain[(size_t) b];
                ltRef[(size_t) b] = ltRef[(size_t) b] <= -119.0f ? bandRef[(size_t) b]
                                                                 : aLt * ltRef[(size_t) b] + (1.0f - aLt) * bandRef[(size_t) b];
            }
        if (++cutoffUpdateCounter >= (int) (frameRate * 0.5f)) { cutoffUpdateCounter = 0; updateCutoff(); }

        float norm = 0.0f; int cnt = 0;
        for (int b = 0; b < nb; ++b)
            if (bandCenter[(size_t) b] >= 500.0f && bandCenter[(size_t) b] <= 2000.0f) { norm += ltMain[(size_t) b]; ++cnt; }
        norm = cnt > 0 ? norm / (float) cnt : 0.0f;
        // mud reference: 0.8-2 kHz only (0.5-0.8 kHz is where boxiness lives; it must not hide in its own reference)
        float normMud = 0.0f; int cntM = 0;
        for (int b = 0; b < nb; ++b)
            if (bandCenter[(size_t) b] >= 800.0f && bandCenter[(size_t) b] <= 2000.0f) { normMud += ltMain[(size_t) b]; ++cntM; }
        normMud = cntM > 0 ? normMud / (float) cntM : norm;
        const float warm = clampv ((float) activeFrames / (frameRate * 2.0f), 0.0f, 1.0f);
        const float amt = params.detail * warm;
        const float fc = cutoffHz.load (std::memory_order_relaxed);
        const ReferenceProfile* rp = params.reference;
        const float refAmt = rp != nullptr ? params.refMatch : 0.0f;
        // voice-aware low end: a higher-pitched reference has its fundamental region higher up; shift the
        // reference's low curve by the pitch difference (in 1/3 octaves) so we match body, not pitch
        float shiftOct = 0.0f;
        if (refAmt > 0.0f && rp->f0 > 60.0f && logF0Init)
            shiftOct = clampv (std::round (3.0f * std::log2 (rp->f0 / std::exp (logF0))), -4.0f, 4.0f) / 3.0f;
        const float aD = snapDetail ? 0.0f : aDetail;
        snapDetail = false;
        for (int b = 0; b < nb; ++b)
        {
            const float f = bandCenter[(size_t) b];
            const float ltn = ltMain[(size_t) b] - norm;
            float C = 0.0f;
            if (f >= 1200.0f)
                C = clampv (clearVocalTarget (f) - ltn, -6.0f, 12.0f);
            else if (f >= 80.0f && f <= 750.0f)
            {
                // mud / boom / boxiness: cut only, up to 12 dB; the voice's fundamental region keeps some weight
                const float ltnMud = ltMain[(size_t) b] - normMud;
                const float tgt = f < 150.0f ? std::max (clearVocalTarget (f), 2.0f) : clearVocalTarget (f) - 1.5f;
                C = std::min (0.0f, clampv (tgt - ltnMud, -12.0f, 0.0f));
            }
            if (C > 0.0f && bandMain[(size_t) b] - refFloor[(size_t) b] < 8.0f) C = 0.0f;   // never lift noise
            if (bweActive && f > fc) C = std::min (C, 0.0f);
            float Ct = C * amt;
            if (refAmt > 0.0f)
            {
                float Cr = 0.0f;
                if (f >= 55.0f && f <= 14000.0f)
                {
                    const float w = smoothWindow (f, 0.0f, 1.0f, 300.0f, 500.0f);    // 1 below 300 Hz, 0 above 500 Hz
                    bool ok1 = false, ok2 = false;
                    const float t1 = refCurveAt (f, ok1);
                    const float t2 = w > 0.0f ? refCurveAt (f * std::exp2 (shiftOct), ok2) : t1;
                    if (ok1 && (w <= 0.0f || ok2))
                    {
                        const float tgt = lerpf (t1, t2, w);
                        const float lo = f <= 100.0f ? -24.0f : f < 200.0f ? -20.0f : -14.0f;
                        const float hi = f < 200.0f ? 0.0f : 11.0f;
                        Cr = clampv (tgt - ltn, lo, hi);
                        if (Cr > 0.0f && bandMain[(size_t) b] - refFloor[(size_t) b] < 8.0f) Cr = 0.0f;
                        if (bweActive && f > fc) Cr = std::min (Cr, 0.0f);
                    }
                }
                Ct = lerpf (Ct, Cr * warm, refAmt);
            }
            detailGain[(size_t) b] = aD * detailGain[(size_t) b] + (1.0f - aD) * Ct;
        }
    }

    // ---------------- Voice-identity guard (limits neural per-band deviation from the input)
    {
        const float id = params.identityGuard ? params.identity : 0.0f;
        const float down = lerpf (30.0f, 4.0f, id), up = lerpf (12.0f, 2.0f, id);
        const float fc = cutoffHz.load (std::memory_order_relaxed);
        for (int b = 0; b < nb; ++b)
        {
            float target = 0.0f;
            const float snr = bandRef[(size_t) b] - refFloor[(size_t) b];
            if (id > 0.0f && snr > 12.0f && (! bweActive || bandCenter[(size_t) b] < fc))
            {
                const float ratio = bandMain[(size_t) b] - bandRef[(size_t) b];
                if (ratio < -down) target = -down - ratio;
                else if (ratio > up) target = up - ratio;
                target *= clampv ((snr - 12.0f) / 6.0f, 0.0f, 1.0f);
                target = clampv (target, -24.0f, 24.0f);
            }
            const float c = std::abs (target) > std::abs (idCorr[(size_t) b]) ? aIdAtt : aIdRel;
            idCorr[(size_t) b] = target + c * (idCorr[(size_t) b] - target);
        }
    }

    // ---------------- apply gains
    for (int k = 0; k < B; ++k)
    {
        const float gdb = -harshRed[(size_t) k] + bandToBin (detailGain, k) + bandToBin (idCorr, k);
        float g = gRev[(size_t) k] * dbToGain (gdb);
        const float lcAmt = std::max (params.detail, params.reference != nullptr ? params.refMatch : 0.0f);
        if (lcAmt > 0.0f)
        {
            const float r = 75.0f / std::max (1.0f, (float) k * binHz);
            g *= lerpf (1.0f, 1.0f / std::sqrt (1.0f + r * r * r * r), std::min (1.0f, lcAmt * 2.0f));   // rumble low-cut
        }
        Y[(size_t) k] *= g;
    }

    // ---------------- Harmonic Recovery (bandwidth extension above the detected cutoff)
    const float amtH = params.harmonic;
    if (amtH > 0.0f && bweActive && cutoffBin > 8 && cutoffBin < B - 2)
    {
        const int kc = cutoffBin;
        int s = kc / 2;
        if (pitch.voiced && pitch.f0 > 60.0f)
        {
            const float f0b = pitch.f0 / binHz;
            const int mult = std::max (1, (int) std::lround ((float) (kc / 2) / f0b));
            s = std::max (2, (int) std::lround (mult * f0b));
            s = std::min (s, kc - 1);
        }
        s = std::max (2, s);
        bwePhase = std::fmod (bwePhase + 2.0 * 3.14159265358979323846 * (double) s * R / N, 2.0 * 3.14159265358979323846);
        const int kmax = std::min (B - 2, (int) (20000.0f / binHz));
        for (int k = kc - s; k < kc; ++k) Ysrc[(size_t) k] = Y[(size_t) k];
        std::array<cfloat, 8> rot {};
        for (int m = 1; m < 8; ++m) rot[(size_t) m] = std::polar (1.0f, (float) std::fmod (m * bwePhase, 2.0 * 3.14159265358979323846));
        for (int k = kc; k <= kmax; ++k)
        {
            int src = k - s, m = 1;
            while (src >= kc && m < 7) { src -= s; ++m; }
            if (src < 1 || src >= kc) continue;
            const float oct = std::log2 ((float) k / (float) kc);
            const float g = amtH * dbToGain (-6.0f - 9.0f * oct);
            Y[(size_t) k] += Ysrc[(size_t) src] * rot[(size_t) m] * g;
        }
    }
}
} // namespace revoice

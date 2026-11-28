// revoice_cli - offline/live test harness that runs the exact plugin engine code.
//
//   revoice_cli selftest
//   revoice_cli info
//   revoice_cli render --in noisy.wav --out out.wav [--mode studio|deep|live] [--block 256]
//                      [--noise 60] [--recon 70] [--dereverb 0] [--declip 0] [--deharsh 0] [--detail 0]
//                      [--harmonic 0] [--identity 70] [--breath 60] [--mic 0] [--gpu]
//                      [--leveler 0] [--strength 0] [--reference ref.wav] [--refmatch 100]
//   revoice_cli refinfo --in ref.wav        (prints the Reference Match profile)
#include <juce_audio_formats/juce_audio_formats.h>
#include "engine/OfflineRenderer.h"
#include "engine/LiveEngine.h"
#include "dsp/Loudness.h"
#include <cstdio>

using namespace revoice;

static bool readWav (const juce::File& f, juce::AudioBuffer<float>& b, double& fs)
{
    juce::AudioFormatManager fm; fm.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (f));
    if (r == nullptr) return false;
    b.setSize ((int) r->numChannels, (int) r->lengthInSamples);
    r->read (&b, 0, (int) r->lengthInSamples, 0, true, true);
    fs = r->sampleRate;
    return true;
}

static bool writeWav (const juce::File& f, const juce::AudioBuffer<float>& b, double fs)
{
    f.deleteFile();
    juce::WavAudioFormat wav;
    auto os = f.createOutputStream();
    if (os == nullptr) return false;
    std::unique_ptr<juce::AudioFormatWriter> w (wav.createWriterFor (os.get(), fs, (unsigned) b.getNumChannels(), 32, {}, 0));
    if (w == nullptr) return false;
    os.release();
    return w->writeFromAudioSampleBuffer (b, 0, b.getNumSamples());
}

// ------------------------------------------------------------------ live simulation
static bool renderLive (const juce::AudioBuffer<float>& in, double fs, const ChainParams& p, int block, bool gpu,
                        juce::AudioBuffer<float>& out, int& latency, juce::String& status)
{
    LiveEngine eng;
    eng.prepare (fs, block, in.getNumChannels(), gpu);
    eng.params().store (p);
    latency = eng.getLatencySamples();
    // wait for model loading like a DAW would keep running audio; here we just wait
    juce::Thread::sleep (100);
    for (int i = 0; i < 400 && eng.getStatusText().startsWith ("Loading"); ++i) juce::Thread::sleep (25);
    juce::Thread::sleep (200);
    status = eng.getStatusText();
    const int C = in.getNumChannels(), n = in.getNumSamples();
    const int total = n + latency;
    out.setSize (C, total);
    std::vector<DelayLine> dry ((size_t) C);
    for (auto& d : dry) d.prepare (latency, block);
    std::vector<std::vector<float>> inB ((size_t) C, std::vector<float> ((size_t) block)), dryB = inB, outB = inB;
    std::vector<const float*> ip ((size_t) C), dp ((size_t) C); std::vector<float*> op ((size_t) C);
    double fromWorker = 0; int blocks = 0;
    for (int pos = 0; pos < total; pos += block)
    {
        const int len = std::min (block, total - pos);
        for (int c = 0; c < C; ++c)
        {
            for (int i = 0; i < len; ++i) inB[(size_t) c][(size_t) i] = pos + i < n ? in.getSample (c, pos + i) : 0.0f;
            dry[(size_t) c].process (inB[(size_t) c].data(), dryB[(size_t) c].data(), len);
            ip[(size_t) c] = inB[(size_t) c].data(); dp[(size_t) c] = dryB[(size_t) c].data(); op[(size_t) c] = outB[(size_t) c].data();
        }
        eng.pushInput (ip.data(), C, len);
        fromWorker += eng.pullOutput (op.data(), dp.data(), C, len, true);   // non-realtime: wait for worker
        ++blocks;
        for (int c = 0; c < C; ++c) out.copyFrom (c, pos, outB[(size_t) c].data(), len);
    }
    status << " | worker coverage " << juce::String (100.0 * fromWorker / std::max (1, blocks), 1) << "%";
    eng.release();
    return true;
}

// ------------------------------------------------------------------ self tests
static int failures = 0;
static void check (bool ok, const juce::String& what)
{
    std::printf ("[%s] %s\n", ok ? "PASS" : "FAIL", what.toRawUTF8());
    if (! ok) ++failures;
}

static float snrDb (const std::vector<float>& ref, const std::vector<float>& x, int from, int to)
{
    double e = 0, s = 0;
    for (int i = from; i < to; ++i) { s += (double) ref[(size_t) i] * ref[(size_t) i]; const double d = x[(size_t) i] - ref[(size_t) i]; e += d * d; }
    return (float) (10.0 * std::log10 (s / std::max (e, 1e-20)));
}

static void testRoundTrip (int fs)
{
    RoundTrip rt; const int chainLat = 777;
    rt.prepare (fs, chainLat, 1024);
    const int L = rt.getHostLatency();
    const int n = fs; // 1 s
    std::vector<float> x ((size_t) n), y;
    for (int i = 0; i < n; ++i) x[(size_t) i] = 0.5f * std::sin (2.0f * kPi * 997.0f * (float) i / (float) fs) + 0.2f * std::sin (2.0f * kPi * 5013.0f * (float) i / (float) fs);
    DelayLine chain; chain.prepare (chainLat, 4096);
    std::vector<float> a (4096), b (4096), h (8192);
    for (int pos = 0; pos < n; pos += 1000)
    {
        const int len = std::min (1000, n - pos);
        const int m = rt.toInternal (x.data() + pos, len, a.data(), 4096);
        chain.process (a.data(), b.data(), m);
        const int k = rt.toHost (b.data(), m, h.data(), 8192);
        y.insert (y.end(), h.begin(), h.begin() + k);
    }
    std::vector<float> ref ((size_t) y.size(), 0.0f);
    for (size_t i = 0; i < y.size(); ++i) ref[i] = (int) i - L >= 0 && (int) i - L < n ? x[(size_t) ((int) i - L)] : 0.0f;
    const float s = snrDb (ref, y, L + 2000, (int) y.size() - 2000);
    check (s > 60.0f, "round trip " + juce::String (fs) + " Hz: integer latency " + juce::String (L) + " samples, alignment SNR " + juce::String (s, 1) + " dB (>60)");
}

static void testStft()
{
    StftAnalyzer a; StftSynthesizer s;
    for (int hop : { 128, 120, 256 })
    {
        a.prepare (9, hop); s.prepare (9, hop);
        const int n = hop * 400;
        std::vector<float> x ((size_t) n), y ((size_t) n);
        juce::Random r (1);
        for (auto& v : x) v = r.nextFloat() * 2.0f - 1.0f;
        std::vector<cfloat> spec (257);
        for (int pos = 0; pos + hop <= n; pos += hop) { a.analyse (x.data() + pos, spec.data()); s.synthesise (spec.data(), y.data() + pos); }
        const int L = s.getLatency();
        std::vector<float> ref ((size_t) n, 0.0f);
        for (int i = L; i < n; ++i) ref[(size_t) i] = x[(size_t) (i - L)];
        check (snrDb (ref, y, 2048, n) > 80.0f, "STFT identity reconstruction, hop " + juce::String (hop) + " (latency " + juce::String (L) + ")");
    }
}

static void testFileResample()
{
    for (auto [a, b] : { std::pair<int,int> { 44100, 48000 }, { 48000, 44100 }, { 96000, 48000 }, { 22050, 48000 } })
    {
        const int n = a * 2;
        std::vector<float> x ((size_t) n);
        auto sig = [] (double t) { return 0.4 * std::sin (2 * 3.14159265358979 * 440.0 * t) + 0.2 * std::sin (2 * 3.14159265358979 * 3001.0 * t + 0.5); };
        for (int i = 0; i < n; ++i) x[(size_t) i] = (float) sig ((double) i / a);
        auto y = resampleOffline (x.data(), n, a, b);
        std::vector<float> ref (y.size());
        for (size_t i = 0; i < y.size(); ++i) ref[i] = (float) sig ((double) i / b);
        const float s = snrDb (ref, y, b / 10, (int) y.size() - b / 10);
        check ((int) y.size() == (int) std::llround ((double) n * b / a) && s > 40.0f,
               "file import resample " + juce::String (a) + " -> " + juce::String (b) + ": length exact, aligned SNR " + juce::String (s, 1) + " dB");
    }
}

static void testDeclipper()
{
    const int n = 48000;
    std::vector<float> clean ((size_t) n), clipped ((size_t) n);
    for (int i = 0; i < n; ++i)
    {
        const float t = (float) i / 48000.0f;
        clean[(size_t) i] = 0.6f * std::sin (2 * kPi * 220 * t) + 0.3f * std::sin (2 * kPi * 440 * t + 0.3f) + 0.15f * std::sin (2 * kPi * 660 * t + 1.0f);
        clipped[(size_t) i] = clampv (clean[(size_t) i], -0.55f, 0.55f);
    }
    std::vector<float> rep = clipped;
    int64_t runs = 0;
    Declipper::processOffline (rep.data(), n, 1.0f, &runs);
    const float before = snrDb (clean, clipped, 2000, n - 2000), after = snrDb (clean, rep, 2000, n - 2000);
    check (after > before + 6.0f && runs > 0, "declipper (offline LSAR): SNR " + juce::String (before, 1) + " -> " + juce::String (after, 1) + " dB, runs " + juce::String (runs));

    Declipper live; Declipper::Config c; live.prepare (c, 512); live.setAmount (1.0f);
    std::vector<float> lo ((size_t) n);
    for (int pos = 0; pos < n; pos += 512) live.process (clipped.data() + pos, lo.data() + pos, std::min (512, n - pos));
    std::vector<float> ref ((size_t) n, 0.0f), refClip ((size_t) n, 0.0f);
    for (int i = c.lookahead; i < n; ++i) { ref[(size_t) i] = clean[(size_t) (i - c.lookahead)]; refClip[(size_t) i] = clipped[(size_t) (i - c.lookahead)]; }
    const float lb = snrDb (ref, refClip, 4000, n - 1000), la = snrDb (ref, lo, 4000, n - 1000);
    check (la > lb + 4.0f, "declipper (live, 128-sample lookahead): SNR " + juce::String (lb, 1) + " -> " + juce::String (la, 1) + " dB");

    std::vector<float> un = clean, unOut ((size_t) n);
    for (auto& v : un) v *= 0.5f;
    Declipper d2; d2.prepare (c, 512); d2.setAmount (1.0f);
    for (int pos = 0; pos < n; pos += 512) d2.process (un.data() + pos, unOut.data() + pos, std::min (512, n - pos));
    check (d2.getRepairedRuns() == 0, "declipper leaves unclipped audio untouched (" + juce::String (d2.getRepairedRuns()) + " false detections)");
}

static void synthVocal (std::vector<float>& x, int n, float f0base, uint32_t seed)
{
    // source-filter "sung" vowel with vibrato, phrases and breaths: deterministic test signal
    juce::Random r ((juce::int64) seed);
    x.assign ((size_t) n, 0.0f);
    double ph = 0.0;
    Biquad f1 = Biquad::peaking (48000, 700, 4, 18), f2 = Biquad::peaking (48000, 1200, 5, 14), f3 = Biquad::peaking (48000, 2600, 6, 10);
    Biquad tilt = Biquad::lowpass (48000, 5000, 0.7);
    for (int i = 0; i < n; ++i)
    {
        const float t = (float) i / 48000.0f;
        const float phrase = std::fmod (t, 2.0f);
        const bool sing = phrase < 1.6f;
        const float env = sing ? std::min (1.0f, phrase * 20.0f) * std::min (1.0f, (1.6f - phrase) * 20.0f) : 0.0f;
        const float f0 = f0base * (1.0f + 0.012f * std::sin (2 * kPi * 5.5f * t));
        ph += f0 / 48000.0;
        if (ph >= 1.0) ph -= 1.0;
        float src = (float) (2.0 * ph - 1.0) * env;        // sawtooth glottal approximation
        float breath = 0.0f;
        if (! sing && phrase > 1.7f && phrase < 1.95f) breath = (r.nextFloat() * 2 - 1) * 0.05f;
        float v = tilt.process (src * 0.3f + breath);
        v = f3.process (f2.process (f1.process (v)));
        x[(size_t) i] = v;
    }
    const float pk = *std::max_element (x.begin(), x.end(), [] (float a, float b) { return std::abs (a) < std::abs (b); });
    for (auto& v : x) v *= 0.5f / std::max (1e-6f, std::abs (pk));
}

static void testSpectralTransparency()
{
    SpectralVocalProcessor sp; sp.prepare (9, 128);
    SpectralVocalProcessor::Params p; p.identityGuard = false; sp.setParams (p);
    std::vector<float> x; synthVocal (x, 96000, 220.0f, 3);
    std::vector<float> y (x.size());
    PitchTracker::Result pr;
    for (size_t pos = 0; pos + 512 <= x.size(); pos += 512) sp.process (x.data() + pos, x.data() + pos, y.data() + pos, 512, pr);
    const int L = sp.getLatency();
    std::vector<float> ref (x.size(), 0.0f);
    for (size_t i = (size_t) L; i < x.size(); ++i) ref[i] = x[i - (size_t) L];
    check (snrDb (ref, y, 4096, (int) x.size() - 1024) > 60.0f, "spectral stage is transparent with all amounts at 0");
}

static void testBwe()
{
    std::vector<float> x; synthVocal (x, 48000 * 6, 196.0f, 5);
    Biquad a = Biquad::lowpass (48000, 6000, 0.707), b = Biquad::lowpass (48000, 6000, 0.707), c = Biquad::lowpass (48000, 6000, 0.707), d = Biquad::lowpass (48000, 6000, 0.707);
    for (auto& v : x) v = d.process (c.process (b.process (a.process (v))));
    SpectralVocalProcessor sp; sp.prepare (9, 128);
    SpectralVocalProcessor::Params p; p.harmonic = 1.0f; p.identityGuard = false; sp.setParams (p);
    std::vector<float> y (x.size());
    PitchTracker pt; pt.prepare();
    for (size_t pos = 0; pos + 512 <= x.size(); pos += 512)
    {
        pt.push (x.data() + pos, 512);
        sp.process (x.data() + pos, x.data() + pos, y.data() + pos, 512, pt.analyse());
    }
    auto hfEnergy = [] (const std::vector<float>& s, size_t from)
    {
        Biquad h1 = Biquad::highpass (48000, 9000, 0.707), h2 = Biquad::highpass (48000, 9000, 0.707);
        double e = 0; for (size_t i = from; i < s.size(); ++i) { const float v = h2.process (h1.process (s[i])); e += (double) v * v; }
        return 10.0 * std::log10 (e + 1e-20);
    };
    const double gain = hfEnergy (y, 48000 * 3) - hfEnergy (x, 48000 * 3);
    check (sp.getDetectedCutoffHz() < 12000.0f && gain > 10.0, "harmonic recovery: detected cutoff " + juce::String (sp.getDetectedCutoffHz(), 0)
           + " Hz, >9 kHz energy +" + juce::String (gain, 1) + " dB");
}

static void testPitch()
{
    std::vector<float> x; synthVocal (x, 48000, 261.63f, 9);
    PitchTracker pt; pt.prepare();
    int voiced = 0, good = 0;
    for (size_t pos = 0; pos + 512 <= 48000; pos += 512)
    {
        pt.push (x.data() + pos, 512);
        auto r = pt.analyse();
        const float t = (float) pos / 48000.0f;
        if (t > 0.1f && t < 1.5f && r.voiced) { ++voiced; if (centsBetween (r.f0, 261.63f) < 60.0f) ++good; }
    }
    check (voiced > 60 && good > voiced * 9 / 10, "pitch tracker: " + juce::String (good) + "/" + juce::String (voiced) + " voiced frames within 60 cents");
}

static void testLiveAlignment (int fs)
{
    // DSP-only chain (no models available in self-test): output must equal dry at the reported latency when all amounts are 0
    juce::AudioBuffer<float> in (1, fs * 2);
    // band-limited (< 18 kHz) multi-tone so the 48 kHz round trip itself is lossless
    for (int i = 0; i < in.getNumSamples(); ++i)
    {
        const float t = (float) i / (float) fs;
        float v = 0.0f; int k = 0;
        for (float f : { 110.0f, 233.0f, 1234.0f, 3071.0f, 5555.0f, 9001.0f, 14321.0f, 17777.0f }) v += std::sin (2 * kPi * f * t + (float) k++);
        in.setSample (0, i, 0.05f * v * std::sin (2 * kPi * 3.0f * t));
    }
    ChainParams p; p.noiseRemoval = 0; p.aiRecon = 0; p.identity = 0; p.breath = 0;
    juce::AudioBuffer<float> out; int lat = 0; juce::String st;
    renderLive (in, fs, p, 256, false, out, lat, st);
    std::vector<float> ref ((size_t) out.getNumSamples(), 0.0f), y ((size_t) out.getNumSamples());
    for (int i = 0; i < out.getNumSamples(); ++i) { y[(size_t) i] = out.getSample (0, i); if (i - lat >= 0 && i - lat < in.getNumSamples()) ref[(size_t) i] = in.getSample (0, i - lat); }
    const float s = snrDb (ref, y, lat + fs / 2, out.getNumSamples() - 100);
    check (s > 35.0f, "live engine @" + juce::String (fs) + " Hz: reported latency " + juce::String (lat) + " samples ("
           + juce::String (1000.0 * lat / fs, 1) + " ms), sample-aligned SNR " + juce::String (s, 1) + " dB  [" + st + "]");
}

static void testMicProfiles()
{
    for (int pidx = 1; pidx <= 4; ++pidx)
    {
        auto h = designMinPhaseFir (builtinMicCurve ((MicProfile) pidx));
        // energy should be front-loaded (minimum phase -> no added latency)
        double e = 0, e64 = 0; for (size_t i = 0; i < h.size(); ++i) { e += (double) h[i] * h[i]; if (i < 64) e64 += (double) h[i] * h[i]; }
        check (e64 / e > 0.9, "mic profile '" + micProfileNames()[pidx] + "' is minimum-phase (" + juce::String (100.0 * e64 / e, 1) + "% energy in first 64 taps)");
    }
}


// synthetic "vocal": harmonic series with a spectral tilt (dB/octave), syllable gating, light noise floor
static std::vector<float> synthVocal (int n, float f0, float tiltDbOct, unsigned seed)
{
    std::vector<float> x ((size_t) n, 0.0f);
    juce::Random rng ((juce::int64) seed);
    for (int k = 1; k * f0 < 16000.0f; ++k)
    {
        const float a = 0.1f * dbToGain (tiltDbOct * std::log2 ((float) k));
        const float ph = rng.nextFloat() * 6.283f;
        const double w = 6.283185307179586 * f0 * k / 48000.0;
        for (int i = 0; i < n; ++i) x[(size_t) i] += a * (float) std::sin (std::fmod (w * i, 6.283185307179586) + ph);
    }
    for (int i = 0; i < n; ++i)
    {
        const float t = std::fmod ((float) i / 48000.0f, 0.33f);
        const float env = t < 0.25f ? std::sin (3.14159f * t / 0.25f) * (0.6f + 0.4f * std::sin ((float) i * 0.00007f)) : 0.0f;
        x[(size_t) i] = x[(size_t) i] * env + 0.00003f * (rng.nextFloat() * 2.0f - 1.0f);
    }
    return x;
}

static void testReferenceMatch()
{
    const int n = 48000 * 8;
    auto toBuf = [] (const std::vector<float>& v) { juce::AudioBuffer<float> b (1, (int) v.size()); b.copyFrom (0, 0, v.data(), (int) v.size()); return b; };
    const auto dull = synthVocal (n, 140.0f, -7.0f, 1), bright = synthVocal (n, 180.0f, -3.5f, 2);
    auto refP = ReferenceProfile::analyse (toBuf (bright), 48000.0, "bright");
    auto ourP = ReferenceProfile::analyse (toBuf (dull), 48000.0, "dull");
    check (refP != nullptr && ourP != nullptr && std::abs (refP->f0 - 180.0f) < 10.0f,
           "reference profile: f0 " + juce::String (refP != nullptr ? refP->f0 : 0.0f, 1) + " Hz (180 expected)");
    if (refP == nullptr || ourP == nullptr) return;
    auto rt = ReferenceProfile::fromVar (juce::JSON::parse (juce::JSON::toString (refP->toVar())));
    bool same = rt != nullptr && std::abs (rt->crestDb - refP->crestDb) < 1e-3f && std::abs (rt->sibP95 - refP->sibP95) < 1e-3f;
    for (int b = 0; same && b < ReferenceProfile::kBands; ++b) same = std::abs (rt->curveDb[(size_t) b] - refP->curveDb[(size_t) b]) < 1e-3f;
    check (same, "reference profile survives the plugin-state round trip (JSON)");

    // spectral stage: two-pass (whole-take analysis, then frozen) match toward the reference
    auto run = [&] (float amt, const ReferenceProfile* r)
    {
        SpectralVocalProcessor sp; sp.prepare (11, 512);
        SpectralVocalProcessor::Params prm; prm.identityGuard = false; prm.refMatch = amt; prm.reference = r;
        sp.setParams (prm);
        std::vector<float> y ((size_t) n);
        PitchTracker::Result pr; pr.voiced = true; pr.f0 = 140.0f;
        const int m = n / 512 * 512;
        sp.process (dull.data(), dull.data(), y.data(), m, pr);
        const auto st = sp.exportAdaptiveState();
        sp.reset(); sp.importAdaptiveState (st, true);
        sp.process (dull.data(), dull.data(), y.data(), m, pr);
        const int L = sp.getLatency();
        std::vector<float> al ((size_t) (m - L));
        for (int i = 0; i < m - L; ++i) al[(size_t) i] = y[(size_t) (i + L)];
        return al;
    };
    auto err = [&] (const ReferenceProfile& p)
    {
        double e = 0; int c = 0;
        for (int b = 0; b < ReferenceProfile::kBands; ++b)
        {
            const float f = ReferenceProfile::bandCentres()[b];
            if (f >= 1000.0f && f <= 10000.0f) { e += std::abs (p.curveDb[(size_t) b] - refP->curveDb[(size_t) b]); ++c; }
        }
        return (float) (e / c);
    };
    const auto off = run (1.0f, nullptr);
    check (snrDb (std::vector<float> (dull.begin(), dull.begin() + (long) off.size()), off, 4096, (int) off.size() - 4096) > 60.0f,
           "Reference Match with no reference loaded is transparent");
    const auto y = run (1.0f, refP.get());
    auto outP = ReferenceProfile::analyse (toBuf (y), 48000.0, "out");
    const float e0 = err (*ourP), e1 = outP != nullptr ? err (*outP) : 99.0f;
    if (juce::SystemStats::getEnvironmentVariable ("REVOICE_DEBUG", {}) == "1" && outP != nullptr)
        for (int b = 0; b < ReferenceProfile::kBands; ++b)
            std::printf ("  %6.0f ref %+6.1f in %+6.1f out %+6.1f\n", ReferenceProfile::bandCentres()[b], refP->curveDb[(size_t) b], ourP->curveDb[(size_t) b], outP->curveDb[(size_t) b]);
    check (e1 < e0 * 0.65f && e1 < 3.0f, "Reference Match EQ: 1-10 kHz tone-curve error " + juce::String (e0, 1) + " -> " + juce::String (e1, 1) + " dB");

    // dynamics: brings the crest factor to the reference's, keeps the loudness
    {
        auto b = toBuf (dull);
        for (int i = 0; i < n; ++i) if ((i / 4800) % 7 == 3) b.getWritePointer (0)[i] *= 2.5f;   // uneven syllables
        const float c0 = crestFactorDb (b.getReadPointer (0), n, 48000.0);
        const float l0 = integratedLoudness (b.getArrayOfReadPointers(), 1, n, 48000.0);
        const float target = c0 - 3.0f;
        matchDynamicsOffline (b, 48000.0, 1.0f, target, std::numeric_limits<float>::quiet_NaN());
        const float c1 = crestFactorDb (b.getReadPointer (0), n, 48000.0);
        const float l1 = integratedLoudness (b.getArrayOfReadPointers(), 1, n, 48000.0);
        check (std::abs (c1 - target) < 1.0f && std::abs (l1 - l0) < 0.5f,
               "Reference dynamics: crest " + juce::String (c0, 1) + " -> " + juce::String (c1, 1) + " dB (target " + juce::String (target, 1)
               + "), loudness " + juce::String (l0, 1) + " -> " + juce::String (l1, 1) + " LUFS");
    }
}

static int runSelfTest()
{
    testStft();
    for (int fs : { 44100, 48000, 96000 }) testRoundTrip (fs);
    testFileResample();
    testDeclipper();
    testPitch();
    testSpectralTransparency();
    testBwe();
    testMicProfiles();
    testReferenceMatch();
    for (int fs : { 44100, 48000, 96000 }) testLiveAlignment (fs);
    std::printf ("\n%d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}

// ------------------------------------------------------------------ main
int main (int argc, char** argv)
{
    juce::StringArray args; for (int i = 1; i < argc; ++i) args.add (argv[i]);
    if (args.isEmpty()) { std::printf ("usage: revoice_cli selftest | info | render --in a.wav --out b.wav [...]\n"); return 2; }
    const auto cmd = args[0];
    auto opt = [&] (const juce::String& name, const juce::String& def) { const int i = args.indexOf ("--" + name); return i >= 0 && i + 1 < args.size() ? args[i + 1] : def; };
    auto has = [&] (const juce::String& name) { return args.contains ("--" + name); };

    if (cmd == "selftest") return runSelfTest();
    if (cmd == "info")
    {
        ModelManager::get().rescan();
        std::printf ("ONNX Runtime: %s %s\n", OrtRuntime::get().ensureLoaded() ? "loaded" : "NOT loaded",
                     (OrtRuntime::get().getVersion() + " " + OrtRuntime::get().getError()).toRawUTF8());
        std::printf ("Model folders:\n");
        for (auto& d : ModelManager::get().getSearchFolders()) std::printf ("  %s\n", d.getFullPathName().toRawUTF8());
        std::printf ("%s\n", ModelManager::get().describe().toRawUTF8());
        std::printf ("Live chain latency @48k: %d samples\n", VocalChain::predictLatency (false));
        juce::String why; std::printf ("Deep Restore engine: %s\n", DeepRestoreClient::isAvailable (why) ? "available" : why.toRawUTF8());
        return 0;
    }
    if (cmd == "dfn")   // diagnostic: DeepFilterNet3 stream alone, frame in -> frame out (no chain)
    {
        juce::AudioBuffer<float> in; double fs = 0;
        if (! readWav (juce::File::getCurrentWorkingDirectory().getChildFile (opt ("in", "")), in, fs) || (int) fs != 48000) { std::printf ("need 48 kHz wav\n"); return 1; }
        ModelManager::get().rescan();
        DeepFilterStream d; juce::String st;
        if (! d.init (has ("gpu"), st)) { std::printf ("init failed: %s\n", st.toRawUTF8()); return 1; }
        const int hop = d.getHop(), n = in.getNumSamples() / hop * hop;
        juce::AudioBuffer<float> out (1, n);
        int errors = 0;
        for (int pos = 0; pos < n; pos += hop)
            if (! d.processHop (in.getReadPointer (0) + pos, out.getWritePointer (0) + pos)) ++errors;
        writeWav (juce::File::getCurrentWorkingDirectory().getChildFile (opt ("out", "dfn.wav")), out, 48000);
        std::printf ("%s hop=%d latency=%d errors=%d\n", st.toRawUTF8(), hop, d.getLatency(), errors);
        return errors == 0 ? 0 : 1;
    }
    if (cmd == "refinfo")
    {
        juce::AudioBuffer<float> in; double fs = 0;
        if (! readWav (juce::File::getCurrentWorkingDirectory().getChildFile (opt ("in", "")), in, fs)) { std::printf ("cannot read\n"); return 1; }
        auto pr = ReferenceProfile::analyse (in, fs, "ref");
        if (pr == nullptr) { std::printf ("analysis failed\n"); return 1; }
        std::printf ("%s\n", juce::JSON::toString (pr->toVar(), true).toRawUTF8());
        return 0;
    }
    if (cmd == "render")
    {
        juce::AudioBuffer<float> in; double fs = 0;
        const juce::File inF = juce::File::getCurrentWorkingDirectory().getChildFile (opt ("in", ""));
        const juce::File outF = juce::File::getCurrentWorkingDirectory().getChildFile (opt ("out", "out.wav"));
        if (! readWav (inF, in, fs)) { std::printf ("cannot read %s\n", inF.getFullPathName().toRawUTF8()); return 1; }
        ChainParams p;
        auto pct = [&] (const char* n, float def) { return opt (n, juce::String (def * 100.0f)).getFloatValue() / 100.0f; };
        p.noiseRemoval = pct ("noise", 0.6f); p.aiRecon = pct ("recon", 0.7f); p.deReverb = pct ("dereverb", 0); p.deClip = pct ("declip", 0);
        p.deHarsh = pct ("deharsh", 0); p.detail = pct ("detail", 0); p.harmonic = pct ("harmonic", 0); p.identity = pct ("identity", 0.7f);
        p.breath = pct ("breath", 0.6f); p.leveler = pct ("leveler", 0.0f); p.strength = opt ("strength", "0").getIntValue(); p.micProfile = opt ("mic", "0").getIntValue();
        const auto mode = opt ("mode", "studio");
        std::shared_ptr<const ReferenceProfile> refProf;
        if (opt ("reference", "").isNotEmpty())
        {
            juce::AudioBuffer<float> rb; double rfs = 0;
            if (! readWav (juce::File::getCurrentWorkingDirectory().getChildFile (opt ("reference", "")), rb, rfs)) { std::printf ("cannot read reference\n"); return 1; }
            refProf = ReferenceProfile::analyse (rb, rfs, "reference");
            if (refProf == nullptr) { std::printf ("reference analysis failed\n"); return 1; }
            p.reference = refProf.get(); p.refMatch = pct ("refmatch", 1.0f);
        }
        juce::AudioBuffer<float> out; juce::String report;
        ModelManager::get().rescan();
        if (mode == "live")
        {
            int lat = 0;
            renderLive (in, fs, p, opt ("block", "256").getIntValue(), has ("gpu"), out, lat, report);
            // compensate the reported latency so files line up for comparison (as the DAW's PDC does)
            juce::AudioBuffer<float> al (out.getNumChannels(), in.getNumSamples());
            for (int c = 0; c < out.getNumChannels(); ++c) al.copyFrom (c, 0, out, c, lat, in.getNumSamples());
            out = al;
            report = "Live: latency " + juce::String (lat) + " samples. " + report;
        }
        else
        {
            OfflineJob job; job.input = in; job.sampleRate = fs; job.params = p; job.preferGpu = has ("gpu");
            job.mode = mode == "deep" ? OfflineMode::DeepRestore : OfflineMode::Studio;
            job.reference = refProf;
            if (! OfflineRenderer::render (job, out, report, nullptr)) { std::printf ("render failed: %s\n", report.toRawUTF8()); return 1; }
        }
        if (out.getNumSamples() != in.getNumSamples()) { std::printf ("LENGTH MISMATCH\n"); return 1; }
        writeWav (outF, out, fs);
        std::printf ("%s\nwrote %s\n", report.toRawUTF8(), outF.getFullPathName().toRawUTF8());
        return 0;
    }
    std::printf ("unknown command\n");
    return 2;
}

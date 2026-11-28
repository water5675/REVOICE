#include "OfflineRenderer.h"
#include <juce_dsp/juce_dsp.h>

namespace revoice
{
OfflineRenderer::OfflineRenderer() : juce::Thread ("REVOICE offline render") {}
OfflineRenderer::~OfflineRenderer() { cancel(); }

bool OfflineRenderer::start (OfflineJob&& j)
{
    if (isThreadRunning()) return false;
    job = std::move (j);
    progress = 0.0f;
    state = State::Running;
    setMessage ("Starting...");
    startThread (juce::Thread::Priority::normal);
    return true;
}

void OfflineRenderer::cancel()
{
    signalThreadShouldExit();
    stopThread (10000);
}

void OfflineRenderer::run()
{
    juce::AudioBuffer<float> out;
    juce::String rep;
    const bool ok = render (job, out, rep, [this] (float f, const juce::String& m)
    {
        progress = f;
        setMessage (m);
        return ! threadShouldExit();
    });
    {
        std::lock_guard<std::mutex> l (lock);
        report = rep;
        message = ok ? "Reconstruction complete" : ("Failed: " + rep.upToFirstOccurrenceOf ("\n", false, false));
    }
    if (ok) result = std::move (out);
    progress = ok ? 1.0f : progress.load();
    state = ok ? State::Done : State::Failed;
}

int OfflineRenderer::estimateLag (const float* a, const float* b, int n, int maxLag)
{
    const int use = std::min (n, 1 << 19);
    int order = 1; while ((1 << order) < 2 * use) ++order;
    const int N = 1 << order;
    juce::dsp::FFT fft (order);
    std::vector<float> A ((size_t) N * 2, 0.0f), Bv ((size_t) N * 2, 0.0f);
    std::copy (a, a + use, A.begin());
    std::copy (b, b + use, Bv.begin());
    fft.performRealOnlyForwardTransform (A.data(), true);
    fft.performRealOnlyForwardTransform (Bv.data(), true);
    for (int k = 0; k <= N / 2; ++k)
    {
        const std::complex<float> ca (A[(size_t) (2 * k)], A[(size_t) (2 * k + 1)]), cb (Bv[(size_t) (2 * k)], Bv[(size_t) (2 * k + 1)]);
        const auto r = std::conj (ca) * cb;
        A[(size_t) (2 * k)] = r.real(); A[(size_t) (2 * k + 1)] = r.imag();
    }
    fft.performRealOnlyInverseTransform (A.data());
    int best = 0; float bv = -1.0f;
    for (int k = -maxLag; k <= maxLag; ++k)
    {
        const float v = std::abs (A[(size_t) ((k + N) % N)]);
        if (v > bv) { bv = v; best = k; }
    }
    return best;
}

/** Whole-buffer DeepFilterNet3 pass (latency compensated, 48 kHz). Returns false if the model is unavailable. */
static bool dfnPassOffline (std::vector<float>& x, bool gpu)
{
    DeepFilterStream d; juce::String st;
    if (! d.init (gpu, st)) return false;
    const int hop = d.getHop(), lat = d.getLatency(), n = (int) x.size();
    const int total = ((n + lat + hop - 1) / hop + 1) * hop;
    std::vector<float> in ((size_t) total, 0.0f), out ((size_t) total, 0.0f);
    std::copy (x.begin(), x.end(), in.begin());
    for (int pos = 0; pos + hop <= total; pos += hop)
        if (! d.processHop (in.data() + pos, out.data() + pos)) return false;
    for (int i = 0; i < n; ++i) x[(size_t) i] = out[(size_t) (i + lat)];
    return true;
}

bool OfflineRenderer::render (const OfflineJob& job, juce::AudioBuffer<float>& out, juce::String& report,
                              std::function<bool (float, const juce::String&)> progressFn)
{
    const auto t0 = juce::Time::getMillisecondCounterHiRes();
    const int C = job.input.getNumChannels(), n = job.input.getNumSamples();
    const int fs = (int) std::lround (job.sampleRate);
    if (C <= 0 || n <= 0) { report = "Nothing captured."; return false; }
    const bool deep = job.mode == OfflineMode::DeepRestore;
    const float gain = dbToGain (job.inputGainDb);
    auto prog = [&] (float f, const juce::String& m) { return progressFn ? progressFn (f, m) : true; };

    juce::StringArray rep;
    rep.add (juce::String ("Mode: ") + (deep ? "Deep Restore" : "Studio"));
    rep.add ("Capture: " + juce::String (C) + " ch, " + juce::String ((double) n / fs, 2) + " s @ " + juce::String (fs) + " Hz");

    // ---------------- set up one chain + round trip per channel
    ChainConfig cfg; cfg.offline = true; cfg.preferGpu = job.preferGpu;
    cfg.loadRevoiceModel = ! deep;      // Deep Restore supplies its own reconstruction
    std::vector<std::unique_ptr<VocalChain>> chains;
    std::vector<RoundTrip> trips ((size_t) C);
    for (int c = 0; c < C; ++c)
    {
        chains.push_back (std::make_unique<VocalChain>());
        juce::String st;
        chains.back()->prepare (cfg, st);
        if (c == 0) rep.add ("Models: " + st);
        chains.back()->getMic().setCustomCurve (job.customCurve);
        ChainParams cp = job.params;
        cp.reference = job.reference.get();
        if (cp.reference == nullptr) cp.refMatch = 0.0f;
        chains.back()->setParams (cp);
        trips[(size_t) c].prepare (fs, chains.back()->getLatency(), 4096);
    }
    const int H = chains[0]->getBlockSize();
    const int L = trips[0].getHostLatency();
    const int pad = L + 2 * (int) std::ceil ((double) H * fs / kInternalRate) + 4096;
    const int total = n + pad;
    rep.add ("Internal latency compensated: " + juce::String (L) + " samples");
    if (! prog (0.02f, "Resampling to 48 kHz")) return false;

    // ---------------- pass 1: host -> 48 kHz
    std::vector<std::vector<float>> x48 ((size_t) C);
    {
        std::vector<float> chunk (4096), o ((size_t) trips[0].maxInternalFor (4096) + 8);
        for (int c = 0; c < C; ++c)
        {
            auto& dst = x48[(size_t) c];
            dst.reserve ((size_t) ((int64_t) total * kInternalRate / fs + 4096));
            const float* src = job.input.getReadPointer (c);
            for (int pos = 0; pos < total; pos += 4096)
            {
                const int len = std::min (4096, total - pos);
                for (int i = 0; i < len; ++i) chunk[(size_t) i] = (pos + i < n) ? src[pos + i] * gain : 0.0f;
                const int m = trips[(size_t) c].toInternal (chunk.data(), len, o.data(), (int) o.size());
                dst.insert (dst.end(), o.begin(), o.begin() + m);
            }
            const size_t padTo = ((dst.size() + (size_t) H - 1) / (size_t) H) * (size_t) H;
            dst.resize (padTo, 0.0f);
        }
    }
    const int len48 = (int) x48[0].size();

    // ---------------- Deep Restore: external neural reconstruction at 48 kHz
    juce::AudioBuffer<float> rec48;
    if (deep)
    {
        juce::AudioBuffer<float> in48 (C, len48);
        int64_t runs = 0;
        for (int c = 0; c < C; ++c)
        {
            std::copy (x48[(size_t) c].begin(), x48[(size_t) c].end(), in48.getWritePointer (c));
            if (job.params.deClip > 0.0f) Declipper::processOffline (in48.getWritePointer (c), len48, job.params.deClip, &runs);
        }
        juce::String engineReport, err;
        const bool ok = DeepRestoreClient::run (in48, rec48, job.deep,
            [&] (float f, const juce::String& m) { return prog (0.05f + 0.55f * f, m); }, engineReport, err);
        if (! ok) { report = "Deep Restore failed: " + err; return false; }
        const int lag = estimateLag (in48.getReadPointer (0), rec48.getReadPointer (0), len48, 4800);
        rep.add ("Engine output alignment offset: " + juce::String (lag) + " samples" + (lag != 0 ? " (corrected)" : ""));
        if (lag != 0)
            for (int c = 0; c < C; ++c)
            {
                auto* p = rec48.getWritePointer (c);
                std::vector<float> tmp (p, p + len48);
                for (int i = 0; i < len48; ++i) { const int s = i + lag; p[i] = (s >= 0 && s < len48) ? tmp[(size_t) s] : 0.0f; }
            }
        if (engineReport.isNotEmpty()) rep.add ("Engine report: " + engineReport.trim());
        if (job.params.strength >= 1)
        {
            prog (0.6f, "Extra noise-removal pass on the reconstruction");
            bool ok = true;
            for (int c = 0; c < C; ++c)
            {
                std::vector<float> v (rec48.getReadPointer (c), rec48.getReadPointer (c) + len48);
                ok = dfnPassOffline (v, job.preferGpu) && ok;
                std::copy (v.begin(), v.end(), rec48.getWritePointer (c));
            }
            rep.add (ok ? "Strength: DeepFilterNet3 applied to the reconstruction" : "Strength: DeepFilterNet3 unavailable for the extra pass");
        }
    }
    else if (job.params.strength >= 1)
    {
        // Studio Strong/Maximum: a doubly-denoised version becomes the AI reconstruction. It enters the chain as the
        // reconstruction branch, so the artifact detector and identity guard still compare it with the ORIGINAL take.
        prog (0.04f, "Strong reconstruction: two noise-removal passes");
        rec48.setSize (C, len48);
        bool ok = true;
        const int passes = job.params.strength >= 2 ? 3 : 2;
        for (int c = 0; c < C; ++c)
        {
            std::vector<float> v (x48[(size_t) c]);
            if (job.params.deClip > 0.0f) Declipper::processOffline (v.data(), len48, job.params.deClip);
            for (int p = 0; p < passes && ok; ++p) ok = dfnPassOffline (v, job.preferGpu);
            std::copy (v.begin(), v.end(), rec48.getWritePointer (c));
        }
        if (! ok) rec48.setSize (0, 0);
        rep.add (ok ? "Strength: " + juce::String (passes) + " DeepFilterNet3 passes used as the reconstruction"
                    : "Strength: DeepFilterNet3 unavailable - normal processing");
    }
    rep.add ("Reconstruction strength: " + juce::String (job.params.strength >= 2 ? "Maximum" : job.params.strength == 1 ? "Strong" : "Normal"));

    // ---------------- pass 2: chain at 48 kHz, then back to host rate
    out.setSize (C, n);
    const bool useRef = job.reference != nullptr && job.params.refMatch > 0.0f;
    // the adaptive EQ (Vocal Detail / Reference Match) is measured over the whole take first, so it is right from
    // the first note: an analysis pass, then the real pass seeded with the whole-take spectrum (held fixed)
    const bool twoPass = job.params.detail > 0.0f || useRef;
    float base = deep ? 0.6f : 0.05f;
    if (twoPass)
    {
        const float span = (0.98f - base) * 0.4f;
        for (int c = 0; c < C; ++c)
        {
            auto& chain = *chains[(size_t) c];
            std::vector<float> y48 ((size_t) H);
            const float* ext = rec48.getNumChannels() > c ? rec48.getReadPointer (c) : nullptr;
            for (int pos = 0; pos + H <= len48; pos += H)
            {
                chain.process (x48[(size_t) c].data() + pos, y48.data(), H, ext != nullptr ? ext + pos : nullptr);
                if ((pos / H) % 64 == 0
                    && ! prog (base + span * ((float) c + (float) pos / (float) len48) / (float) C, "Analysing channel " + juce::String (c + 1)))
                    return false;
            }
            const auto st = chain.exportAdaptiveState();
            chain.reset();
            chain.importAdaptiveState (st, true);
            if (c == 0 && useRef && chain.getVoiceF0() > 0.0f)
                rep.add ("Reference Match: \"" + job.reference->name + "\" at " + juce::String (job.params.refMatch * 100.0f, 0)
                         + " %, voice f0 " + juce::String (chain.getVoiceF0(), 0) + " Hz vs reference " + juce::String (job.reference->f0, 0) + " Hz");
        }
        rep.add ("Adaptive EQ measured over the whole take (two-pass render)");
        base += span;
    }
    for (int c = 0; c < C; ++c)
    {
        auto& chain = *chains[(size_t) c];
        std::vector<float> y48 ((size_t) H), host ((size_t) trips[(size_t) c].maxHostFor (H) + 8);
        std::vector<float> yh; yh.reserve ((size_t) total + 4096);
        const float* ext = rec48.getNumChannels() > c ? rec48.getReadPointer (c) : nullptr;
        for (int pos = 0; pos + H <= len48; pos += H)
        {
            chain.process (x48[(size_t) c].data() + pos, y48.data(), H, ext != nullptr ? ext + pos : nullptr);
            const int m = trips[(size_t) c].toHost (y48.data(), H, host.data(), (int) host.size());
            yh.insert (yh.end(), host.begin(), host.begin() + m);
            if ((pos / H) % 64 == 0
                && ! prog (base + (0.98f - base) * ((float) c + (float) pos / (float) len48) / (float) C, "Reconstructing channel " + juce::String (c + 1)))
                return false;
        }
        float* o = out.getWritePointer (c);
        for (int i = 0; i < n; ++i)
        {
            const size_t s = (size_t) (i + L);
            o[i] = s < yh.size() ? yh[s] : 0.0f;
        }
        if (juce::SystemStats::getEnvironmentVariable ("REVOICE_DEBUG", {}) == "1") rep.add ("detail gain/lt: " + chain.debugDetail());
        const auto& ad = chain.getDfnDetector().stats; const auto& ar = chain.getRecDetector().stats;
        rep.add ("Ch" + juce::String (c + 1) + ": declipped runs " + juce::String (chain.getDeclippedRuns())
                 + ", est. T60 " + juce::String (chain.getT60(), 2) + " s"
                 + ", detected bandwidth " + (chain.getCutoffHz() >= 23999.0f ? juce::String ("full") : juce::String (chain.getCutoffHz() / 1000.0f, 1) + " kHz")
                 + ", artifact fallbacks DFN " + juce::String ((juce::int64) (ad.vocalLoss + ad.pitchDrift + ad.addedEnergy + ad.nonFinite))
                 + " / recon " + juce::String ((juce::int64) (ar.vocalLoss + ar.pitchDrift + ar.addedEnergy + ar.nonFinite))
                 + ", inference errors " + juce::String ((juce::int64) chain.getStatus().inferenceErrors.load()));
    }
    if (job.params.leveler > 0.0f)
    {
        prog (0.99f, "Levelling");
        juce::String lr;
        levelOffline (out, job.sampleRate, job.params.leveler, &lr);
        rep.add (lr);
    }
    if (useRef)
    {
        prog (0.995f, "Matching reference dynamics");
        juce::String lr;
        matchDynamicsOffline (out, job.sampleRate, job.params.refMatch, job.reference->crestDb,
                              job.params.leveler > 0.0f ? kLevelerTargetLufs : std::numeric_limits<float>::quiet_NaN(), &lr);
        rep.add (lr);
    }
    const double secs = (juce::Time::getMillisecondCounterHiRes() - t0) / 1000.0;
    rep.add ("Render time " + juce::String (secs, 1) + " s (" + juce::String (((double) n / fs) / std::max (1e-3, secs), 1) + "x real time)");
    report = rep.joinIntoString ("\n");
    prog (1.0f, "Done");
    return true;
}
} // namespace revoice

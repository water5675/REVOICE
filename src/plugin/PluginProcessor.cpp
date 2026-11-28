#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "Presets.h"
#include "../dsp/Resampler.h"

namespace revoice
{
RevoiceProcessor::RevoiceProcessor()
    : juce::AudioProcessor (BusesProperties()
                              .withInput ("Input", juce::AudioChannelSet::stereo(), true)
                              .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, nullptr, "REVOICE", pid::createLayout())
{
    // Model discovery is cheap (manifest JSON only); sessions load on worker threads.
    ModelManager::get().rescan();
    startTimerHz (30);
}

RevoiceProcessor::~RevoiceProcessor()
{
    stopTimer();
    renderer.cancel();
    live.release();
}

bool RevoiceProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto in = layouts.getMainInputChannelSet(), out = layouts.getMainOutputChannelSet();
    if (in != out) return false;
    return out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo();
}

void RevoiceProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    currentRate = sampleRate;
    maxBlock = std::max (16, samplesPerBlock);
    numChannels = std::max (1, getTotalNumOutputChannels());

    lastGpu = param (pid::useGpu) > 0.5f;
    live.prepare (sampleRate, maxBlock, numChannels, lastGpu);
    if (customCurveCsv.isNotEmpty()) live.setMicCustomCurve (parseResponseCsv (customCurveCsv));
    live.params().store (currentChainParams());
    latency = live.getLatencySamples();
    setLatencySamples (latency);

    inScratch.setSize (numChannels, maxBlock);
    dryScratch.setSize (numChannels, maxBlock);
    procScratch.setSize (numChannels, maxBlock);
    dryDelay.assign ((size_t) numChannels, DelayLine());
    for (auto& d : dryDelay) d.prepare (latency, maxBlock);

    for (auto* s : { &inGainSm, &outGainSm, &wetSm }) s->reset (sampleRate, 0.03);
    matchGainSm.reset (sampleRate, 0.5);
    inGainSm.setCurrentAndTargetValue (dbToGain (param (pid::inGain)));
    outGainSm.setCurrentAndTargetValue (dbToGain (param (pid::outGain)));
    wetSm.setCurrentAndTargetValue (param (pid::dryWet) * 0.01f);
    matchGainSm.setCurrentAndTargetValue (1.0f);
    loudA.prepare (sampleRate, numChannels);
    loudB.prepare (sampleRate, numChannels);
}

void RevoiceProcessor::releaseResources() { live.release(); }

ChainParams RevoiceProcessor::currentChainParams() const noexcept
{
    ChainParams p;
    p.aiRecon = param (pid::aiRecon) * 0.01f;
    p.noiseRemoval = param (pid::noise) * 0.01f;
    p.deReverb = param (pid::deReverb) * 0.01f;
    p.deClip = param (pid::deClip) * 0.01f;
    p.deHarsh = param (pid::deHarsh) * 0.01f;
    p.detail = param (pid::detail) * 0.01f;
    p.harmonic = param (pid::harmonic) * 0.01f;
    p.identity = param (pid::identity) * 0.01f;
    p.breath = param (pid::breath) * 0.01f;
    p.leveler = param (pid::leveler) * 0.01f;
    p.strength = (int) param (pid::strength);
    p.micProfile = (int) param (pid::mic);
    p.reference = refRaw.load();
    p.refMatch = p.reference != nullptr ? param (pid::refMatch) * 0.01f : 0.0f;
    return p;
}

void RevoiceProcessor::pushCaptureChannels (const juce::AudioBuffer<float>& raw, int n) noexcept
{
    const int w = captureWritten.load (std::memory_order_relaxed);
    const int room = capture.getNumSamples() - w;
    const int m = std::min (room, n);
    for (int c = 0; c < capture.getNumChannels(); ++c)
        capture.copyFrom (c, w, raw, std::min (c, raw.getNumChannels() - 1), 0, m);
    captureWritten.store (w + m, std::memory_order_release);
    if (m < n) captureState = CaptureState::Captured;   // capacity reached
}

void RevoiceProcessor::renderPreview (juce::AudioBuffer<float>& wet, juce::AudioBuffer<float>& dryOut, int n, int64_t hostPos, bool hostPlaying) noexcept
{
    const juce::SpinLock::ScopedTryLockType l (resultLock);
    if (! l.isLocked() || ! processedReady.load() || std::abs (captureRate - currentRate) > 0.5) return;
    const int len = processed.getNumSamples();
    int64_t pos;
    if (hostPlaying && captureTimelineStart.load() >= 0)
        pos = hostPos - latency - captureTimelineStart.load();     // host compensates our latency
    else
    {
        pos = previewPos;
        previewPos += n;
        if (previewPos >= len) previewing = false;
    }
    const float g = inGainSm.getTargetValue();
    for (int c = 0; c < wet.getNumChannels(); ++c)
    {
        const int sc = std::min (c, processed.getNumChannels() - 1);
        float* w = wet.getWritePointer (c); float* d = dryOut.getWritePointer (c);
        const float* p = processed.getReadPointer (sc); const float* o = capture.getReadPointer (sc);
        for (int i = 0; i < n; ++i)
        {
            const int64_t idx = pos + i;
            const bool in = idx >= 0 && idx < len;
            w[i] = in ? p[idx] : 0.0f;
            d[i] = in ? o[idx] * g : 0.0f;
        }
    }
}

void RevoiceProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;
    const int total = buffer.getNumSamples();
    const int C = std::min (numChannels, buffer.getNumChannels());
    if (C <= 0 || total <= 0) return;

    bool playing = false; int64_t hostPos = 0;
    if (auto* ph = getPlayHead())
        if (auto pos = ph->getPosition())
        {
            playing = pos->getIsPlaying();
            hostPos = pos->getTimeInSamples().orFallback (0);
        }

    // ---- capture state machine (raw, pre-gain input: the original is never altered)
    auto st = captureState.load();
    if (st == CaptureState::Armed && (! syncTransport.load() || playing))
    {
        captureTimelineStart = playing ? hostPos : -1;
        captureState = st = CaptureState::Recording;
        sawPlaying = playing;
    }
    if (st == CaptureState::Recording && syncTransport.load() && sawPlaying.load() && ! playing)
        captureState = st = CaptureState::Captured;

    live.params().store (currentChainParams());
    inGainSm.setTargetValue (dbToGain (param (pid::inGain)));
    outGainSm.setTargetValue (dbToGain (param (pid::outGain)));
    wetSm.setTargetValue (param (pid::dryWet) * 0.01f);
    const auto mode = (ProcessingMode) (int) param (pid::mode);
    const bool monitor = param (pid::monitor) > 0.5f;
    const bool listenA = param (pid::abSelect) > 0.5f;
    const bool match = param (pid::levelMatch) > 0.5f;
    const bool offlineBounce = isNonRealtime();

    for (int off = 0; off < total; off += maxBlock)
    {
        const int n = std::min (maxBlock, total - off);
        juce::AudioBuffer<float> raw (buffer.getArrayOfWritePointers(), C, off, n);

        if (captureState.load() == CaptureState::Recording) pushCaptureChannels (raw, n);

        float inPk = 0.0f;
        for (int i = 0; i < n; ++i)
        {
            const float g = inGainSm.getNextValue();
            for (int c = 0; c < C; ++c) { const float v = raw.getSample (c, i) * g; inScratch.setSample (c, i, v); inPk = std::max (inPk, std::abs (v)); }
        }
        inLevel = gainToDb (inPk, -100.0f);

        live.pushInput (inScratch.getArrayOfReadPointers(), C, n);
        for (int c = 0; c < C; ++c) dryDelay[(size_t) c].process (inScratch.getReadPointer (c), dryScratch.getWritePointer (c), n);
        live.pullOutput (procScratch.getArrayOfWritePointers(), dryScratch.getArrayOfReadPointers(), C, n, offlineBounce);

        if (mode != ProcessingMode::Live && ! monitor)
            for (int c = 0; c < C; ++c) procScratch.copyFrom (c, 0, dryScratch, c, 0, n);

        const bool prev = previewing.load();
        if (prev) renderPreview (procScratch, dryScratch, n, hostPos + off, playing);

        // Dry/Wet in the (time-aligned) mix domain
        for (int i = 0; i < n; ++i)
        {
            const float w = wetSm.getNextValue();
            for (int c = 0; c < C; ++c)
            {
                const float d = dryScratch.getSample (c, i);
                procScratch.setSample (c, i, d + w * (procScratch.getSample (c, i) - d));
            }
        }

        // level-matched A/B: B (processed) is gain-matched to A (original) loudness
        loudA.process (dryScratch.getArrayOfReadPointers(), C, n);
        loudB.process (procScratch.getArrayOfReadPointers(), C, n);
        float mdb = prev ? previewMatchDb : clampv (loudA.getLufs() - loudB.getLufs(), -18.0f, 18.0f);
        if (loudA.getLufs() < -60.0f && ! prev) mdb = levelMatchDb.load();   // hold during silence
        levelMatchDb = mdb;
        matchGainSm.setTargetValue (match ? dbToGain (mdb) : 1.0f);

        float outPk = 0.0f;
        for (int i = 0; i < n; ++i)
        {
            const float mg = matchGainSm.getNextValue();
            const float og = outGainSm.getNextValue();
            for (int c = 0; c < C; ++c)
            {
                const float v = (listenA ? dryScratch.getSample (c, i) : procScratch.getSample (c, i) * mg) * og;
                raw.setSample (c, i, v);
                outPk = std::max (outPk, std::abs (v));
            }
        }
        outLevel = gainToDb (outPk, -100.0f);
    }
    for (int c = C; c < buffer.getNumChannels(); ++c) buffer.clear (c, 0, total);
}

// ---------------------------------------------------------------- offline workflow
void RevoiceProcessor::captureToggle (bool sync)
{
    const auto st = captureState.load();
    if (st == CaptureState::Recording || st == CaptureState::Armed)
    {
        captureState = captureWritten.load() > 0 ? CaptureState::Captured : CaptureState::Idle;
        return;
    }
    // (re)arm: allocate on the message thread, never on the audio thread
    previewing = false;
    processedReady = false;
    captureState = CaptureState::Idle;
    sourceName.clear();
    {
        const juce::SpinLock::ScopedLockType l (resultLock);
        captureRate = currentRate;
        capture.setSize (numChannels, (int) (capacitySeconds * currentRate), false, true, false);
        capture.clear();
        processed.setSize (0, 0);
    }
    captureWritten = 0;
    captureTimelineStart = -1;
    syncTransport = sync;
    sawPlaying = false;
    captureState = CaptureState::Armed;
}

void RevoiceProcessor::clearCapture()
{
    previewing = false; processedReady = false;
    captureState = CaptureState::Idle;
    const juce::SpinLock::ScopedLockType l (resultLock);
    capture.setSize (0, 0); processed.setSize (0, 0);
    captureWritten = 0;
}

bool RevoiceProcessor::loadAudioFile (const juce::File& f, juce::String& err)
{
    juce::AudioFormatManager fm;
    fm.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (f));
    if (r == nullptr) { err = "Can't read " + f.getFileName() + " (supported: WAV, AIFF, FLAC, OGG, MP3)."; return false; }
    const double srcRate = r->sampleRate;
    const double maxSeconds = 20.0 * 60.0;
    if ((double) r->lengthInSamples / srcRate > maxSeconds) { err = "File is longer than 20 minutes."; return false; }
    if (renderer.getState() == OfflineRenderer::State::Running) { err = "Wait for the current reconstruction to finish."; return false; }

    juce::AudioBuffer<float> src ((int) r->numChannels, (int) r->lengthInSamples);
    r->read (&src, 0, (int) r->lengthInSamples, 0, true, true);

    const int rate = (int) std::lround (currentRate);
    const int C = numChannels;
    // channel mapping: mono file -> both channels, stereo file into a mono insert -> mix down
    std::vector<std::vector<float>> chans ((size_t) C);
    for (int c = 0; c < C; ++c)
    {
        auto& v = chans[(size_t) c];
        v.assign ((size_t) src.getNumSamples(), 0.0f);
        if (C == 1 && src.getNumChannels() > 1)
            for (int k = 0; k < src.getNumChannels(); ++k)
                juce::FloatVectorOperations::addWithMultiply (v.data(), src.getReadPointer (k), 1.0f / (float) src.getNumChannels(), src.getNumSamples());
        else
            std::copy (src.getReadPointer (std::min (c, src.getNumChannels() - 1)), src.getReadPointer (std::min (c, src.getNumChannels() - 1)) + src.getNumSamples(), v.begin());
    }
    // resample to the session rate (Kaiser-sinc polyphase, delay-compensated)
    const int srcRateI = (int) std::lround (srcRate);
    if (srcRateI != rate)
        for (auto& v : chans) v = resampleOffline (v.data(), (int) v.size(), srcRateI, rate);
    const int n = (int) chans[0].size();
    previewing = false;
    processedReady = false;
    captureState = CaptureState::Idle;
    {
        const juce::SpinLock::ScopedLockType l (resultLock);
        captureRate = currentRate;
        capture.setSize (C, n, false, true, false);
        for (int c = 0; c < C; ++c) capture.copyFrom (c, 0, chans[(size_t) c].data(), n);
        processed.setSize (0, 0);
    }
    captureWritten = n;
    captureTimelineStart = -1;          // preview plays free-running from the start of the file
    sourceName = f.getFileNameWithoutExtension();
    lastReport = "Loaded " + f.getFileName() + " (" + juce::String ((double) n / currentRate, 1) + " s"
                 + (srcRateI != rate ? ", resampled " + juce::String (srcRateI) + " -> " + juce::String (rate) + " Hz" : juce::String())
                 + "). Press Reconstruct.";
    captureState = CaptureState::Captured;
    // dropping a file only makes sense in an offline mode
    if ((ProcessingMode) (int) param (pid::mode) == ProcessingMode::Live)
        if (auto* pm = apvts.getParameter (pid::mode)) pm->setValueNotifyingHost (pm->convertTo0to1 ((float) ProcessingMode::Studio));
    return true;
}

juce::File RevoiceProcessor::exportForDrag (juce::String& err)
{
    auto dir = juce::File::getSpecialLocation (juce::File::tempDirectory).getChildFile ("REVOICE");
    dir.createDirectory();
    auto f = dir.getChildFile ((sourceName.isNotEmpty() ? sourceName : juce::String ("vocal")) + "_REVOICE.wav");
    return exportWav (f, false, err) ? f : juce::File();
}

double RevoiceProcessor::getCapturedSeconds() const noexcept { return captureWritten.load() / std::max (1.0, captureRate); }

bool RevoiceProcessor::reconstruct (juce::String& why)
{
    if (captureState.load() != CaptureState::Captured) { why = "Capture a take first (press Capture, perform, press Stop)."; return false; }
    const int n = captureWritten.load();
    if (n < (int) (0.25 * captureRate)) { why = "Capture is too short."; return false; }
    if (renderer.getState() == OfflineRenderer::State::Running) { why = "Already reconstructing."; return false; }
    const auto mode = (ProcessingMode) (int) param (pid::mode);

    OfflineJob job;
    job.input.setSize (capture.getNumChannels(), n);
    for (int c = 0; c < capture.getNumChannels(); ++c) job.input.copyFrom (c, 0, capture, c, 0, n);
    job.sampleRate = captureRate;
    job.params = currentChainParams();
    job.inputGainDb = param (pid::inGain);
    job.mode = mode == ProcessingMode::DeepRestore ? OfflineMode::DeepRestore : OfflineMode::Studio;
    job.preferGpu = param (pid::useGpu) > 0.5f;
    job.customCurve = parseResponseCsv (customCurveCsv);
    job.deep.superResolution = param (pid::superRes) > 0.5f;
    job.deep.generative = param (pid::generative) > 0.5f;
    job.deep.device = job.preferGpu ? "cuda" : "auto";
    job.deep.strength = job.params.strength;
    job.reference = reference;
    if (job.mode == OfflineMode::DeepRestore && ! DeepRestoreClient::isAvailable (why)) return false;

    previewing = false;
    processedReady = false;
    renderPending = renderer.start (std::move (job));
    if (! renderPending) why = "Renderer busy.";
    return renderPending.load();
}

void RevoiceProcessor::previewToggle()
{
    if (previewing.load()) { previewing = false; return; }
    if (! processedReady.load()) return;
    previewPos = 0;
    previewing = true;
}

bool RevoiceProcessor::exportWav (const juce::File& f, bool alsoOriginal, juce::String& err)
{
    if (! processedReady.load()) { err = "Nothing reconstructed yet."; return false; }
    juce::AudioBuffer<float> mix, orig;
    {
        const juce::SpinLock::ScopedLockType l (resultLock);
        mix.makeCopyOf (processed);
        orig.setSize (processed.getNumChannels(), processed.getNumSamples());
        for (int c = 0; c < orig.getNumChannels(); ++c) orig.copyFrom (c, 0, capture, c, 0, orig.getNumSamples());
    }
    const float ig = dbToGain (param (pid::inGain)), og = dbToGain (param (pid::outGain)), w = param (pid::dryWet) * 0.01f;
    for (int c = 0; c < mix.getNumChannels(); ++c)
    {
        float* m = mix.getWritePointer (c); const float* o = orig.getReadPointer (c);
        for (int i = 0; i < mix.getNumSamples(); ++i) m[i] = (o[i] * ig + w * (m[i] - o[i] * ig)) * og;
    }
    auto write = [&] (const juce::File& file, const juce::AudioBuffer<float>& b, const juce::String& desc)
    {
        file.deleteFile();
        juce::WavAudioFormat wav;
        const auto ts = (juce::int64) std::max<int64_t> (0, captureTimelineStart.load());
        auto meta = juce::WavAudioFormat::createBWAVMetadata (desc, "REVOICE " REVOICE_VERSION_STRING, {}, juce::Time::getCurrentTime(), ts, {});
        auto os = file.createOutputStream();
        if (os == nullptr) return false;
        std::unique_ptr<juce::AudioFormatWriter> wr (wav.createWriterFor (os.get(), captureRate, (unsigned) b.getNumChannels(), 32, meta, 0));
        if (wr == nullptr) return false;
        os.release();
        return wr->writeFromAudioSampleBuffer (b, 0, b.getNumSamples());
    };
    if (! write (f, mix, "REVOICE reconstruction")) { err = "Could not write " + f.getFullPathName(); return false; }
    if (alsoOriginal)
    {
        auto of = f.getSiblingFile (f.getFileNameWithoutExtension() + "_original.wav");
        if (! write (of, orig, "REVOICE original capture (unaltered)")) { err = "Could not write " + of.getFullPathName(); return false; }
    }
    return true;
}

void RevoiceProcessor::setReference (std::shared_ptr<const ReferenceProfile> r)
{
    if (r != nullptr && (refKeepAlive.empty() || refKeepAlive.back() != r))
    {
        refKeepAlive.push_back (r);
        if (refKeepAlive.size() > 16) refKeepAlive.erase (refKeepAlive.begin());   // older ones: no thread can still hold them
    }
    reference = r;
    refRaw = r.get();
    live.params().store (currentChainParams());
}

bool RevoiceProcessor::loadReference (const juce::File& f, juce::String& err)
{
    juce::AudioFormatManager fm;
    fm.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (f));
    if (r == nullptr) { err = "Can't read " + f.getFileName() + " (supported: WAV, AIFF, FLAC, OGG, MP3)."; return false; }
    const auto len = (int) std::min<juce::int64> (r->lengthInSamples, (juce::int64) (r->sampleRate * 300.0));
    if (len < (int) r->sampleRate * 3) { err = "Reference is too short (needs at least 3 s of vocal)."; return false; }
    juce::AudioBuffer<float> src ((int) r->numChannels, len);
    r->read (&src, 0, len, 0, true, true);
    auto prof = ReferenceProfile::analyse (src, r->sampleRate, f.getFileNameWithoutExtension());
    if (prof == nullptr) { err = "No vocal found in " + f.getFileName() + "."; return false; }
    setReference (prof);
    if (param (pid::refMatch) <= 0.0f)
        if (auto* p = apvts.getParameter (pid::refMatch)) p->setValueNotifyingHost (1.0f);
    return true;
}

void RevoiceProcessor::clearReference()
{
    setReference (nullptr);
}

bool RevoiceProcessor::loadCustomMicCurve (const juce::File& csv, juce::String& err)
{
    const auto text = csv.loadFileAsString();
    auto pts = parseResponseCsv (text);
    if (pts.empty()) { err = "No valid 'frequency, dB' rows found."; return false; }
    customCurveCsv = text;
    customCurveName = csv.getFileNameWithoutExtension();
    live.setMicCustomCurve (pts);
    if (auto* p = apvts.getParameter (pid::mic)) p->setValueNotifyingHost (p->convertTo0to1 ((float) MicProfile::CustomCsv));
    return true;
}

void RevoiceProcessor::timerCallback()
{
    // GPU preference changed: rebuild the live engine (model sessions are re-created on the worker)
    const bool gpuNow = param (pid::useGpu) > 0.5f;
    if (gpuNow != lastGpu)
    {
        lastGpu = gpuNow;
        if (getSampleRate() > 0)
        {
            suspendProcessing (true);
            prepareToPlay (getSampleRate(), maxBlock);
            suspendProcessing (false);
        }
    }
    const auto st = renderer.getState();
    if (renderPending.load() && st == OfflineRenderer::State::Done)
    {
        const auto& r = renderer.getResult();
        float la, lb;
        {
            juce::AudioBuffer<float> origGain (r.getNumChannels(), r.getNumSamples());
            const float ig = dbToGain (param (pid::inGain));
            for (int c = 0; c < r.getNumChannels(); ++c) { origGain.copyFrom (c, 0, capture, c, 0, r.getNumSamples()); origGain.applyGain (c, 0, r.getNumSamples(), ig); }
            la = integratedLoudness (origGain.getArrayOfReadPointers(), r.getNumChannels(), r.getNumSamples(), captureRate);
            lb = integratedLoudness (r.getArrayOfReadPointers(), r.getNumChannels(), r.getNumSamples(), captureRate);
        }
        {
            const juce::SpinLock::ScopedLockType l (resultLock);
            processed.makeCopyOf (r);
        }
        previewMatchDb = clampv (la - lb, -18.0f, 18.0f);
        lastReport = renderer.getReport() + "\nLevel match (B -> A): " + juce::String (previewMatchDb, 1) + " dB";
        processedReady = true;
        renderPending = false;
    }
    else if (renderPending.load() && st == OfflineRenderer::State::Failed)
    {
        lastReport = renderer.getReport();
        renderPending = false;
    }
}

// ---------------------------------------------------------------- programs / state
int RevoiceProcessor::getNumPrograms() { return (int) factoryPresets().size(); }
void RevoiceProcessor::setCurrentProgram (int index) { currentProgram = index; applyFactoryPreset (apvts, index); }
const juce::String RevoiceProcessor::getProgramName (int index)
{
    const auto& p = factoryPresets();
    return index >= 0 && index < (int) p.size() ? juce::String (p[(size_t) index].name) : juce::String();
}

void RevoiceProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    auto state = apvts.copyState();
    state.setProperty ("customCurveCsv", customCurveCsv, nullptr);
    state.setProperty ("customCurveName", customCurveName, nullptr);
    state.setProperty ("program", currentProgram, nullptr);
    state.setProperty ("referenceProfile", reference != nullptr ? juce::JSON::toString (reference->toVar(), true) : juce::String(), nullptr);
    if (auto xml = state.createXml()) copyXmlToBinary (*xml, destData);
}

void RevoiceProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    if (auto xml = getXmlFromBinary (data, sizeInBytes))
        if (xml->hasTagName (apvts.state.getType()))
        {
            auto vt = juce::ValueTree::fromXml (*xml);
            customCurveCsv = vt.getProperty ("customCurveCsv", "").toString();
            customCurveName = vt.getProperty ("customCurveName", "").toString();
            currentProgram = (int) vt.getProperty ("program", 0);
            const auto refJson = vt.getProperty ("referenceProfile", "").toString();
            vt.removeProperty ("referenceProfile", nullptr);
            apvts.replaceState (vt);
            setReference (refJson.isNotEmpty() ? ReferenceProfile::fromVar (juce::JSON::parse (refJson)) : nullptr);
            if (customCurveCsv.isNotEmpty()) live.setMicCustomCurve (parseResponseCsv (customCurveCsv));
        }
}

juce::AudioProcessorEditor* RevoiceProcessor::createEditor() { return new RevoiceEditor (*this); }
} // namespace revoice

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new revoice::RevoiceProcessor(); }

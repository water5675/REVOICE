#include "LiveEngine.h"

#if JUCE_WINDOWS
 #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
 #endif
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
#endif

namespace revoice
{
static constexpr int kWorkerChunk = 1024;

LiveEngine::LiveEngine() : juce::Thread ("REVOICE live worker") {}
LiveEngine::~LiveEngine() { release(); }

void LiveEngine::release()
{
    signalThreadShouldExit();
    stopThread (4000);
    chainsReady = false;
}

void LiveEngine::prepare (double sampleRate, int maxBlockIn, int numChannels, bool preferGpu)
{
    release();
    fs = (int) std::lround (sampleRate);
    numCh = std::max (1, numChannels);
    maxBlock = std::max (16, maxBlockIn);
    gpu = preferGpu;

    const int chainLat = VocalChain::predictLatency (false);
    const int H = VocalChain::predictBlockSize();
    trips.assign ((size_t) numCh, RoundTrip());
    for (auto& t : trips) t.prepare (fs, chainLat, kWorkerChunk);
    rtLatency = trips[0].getHostLatency();

    // scheduling slack: one 48 kHz block of buffering, the host block (input of the current callback
    // is not yet visible to the worker), one more host block of compute headroom and 4 ms jitter.
    const int hostBlock = std::min (maxBlock, 4096);
    const int slack = (int) std::ceil ((double) H * fs / kInternalRate) + 2 * hostBlock + (int) (0.004 * fs) + 32;
    reportedLatency = rtLatency + slack;

    ringSize = 1;
    while (ringSize < 2 * reportedLatency + 4 * maxBlock + fs) ringSize <<= 1;
    ringMask = ringSize - 1;
    inRing.assign ((size_t) numCh, std::vector<float> ((size_t) ringSize, 0.0f));
    outRing.assign ((size_t) numCh, std::vector<float> ((size_t) ringSize, 0.0f));

    const int max48 = trips[0].maxInternalFor (kWorkerChunk) + 8;
    const int maxHost = trips[0].maxHostFor (H) + 8;
    scratchHost.assign ((size_t) numCh, std::vector<float> ((size_t) kWorkerChunk, 0.0f));
    scratch48.assign ((size_t) numCh, std::vector<float> ((size_t) max48, 0.0f));
    fifo48.assign ((size_t) numCh, std::vector<float> ((size_t) (H + max48 + 8), 0.0f));
    block48.assign ((size_t) numCh, std::vector<float> ((size_t) H, 0.0f));
    out48.assign ((size_t) numCh, std::vector<float> ((size_t) H, 0.0f));
    hostOut.assign ((size_t) numCh, std::vector<float> ((size_t) maxHost, 0.0f));
    fifoCount.assign ((size_t) numCh, 0);

    {
        std::lock_guard<std::mutex> l (statusLock);
        chains.clear();
        for (int c = 0; c < numCh; ++c) chains.push_back (std::make_unique<VocalChain>());
    }

    inWritten = 0; outWritten = 0; outValidFrom = 0; audioPos = 0;
    readPos = 0; workerBase = 0; producedHost = 0;
    resetRequest = -1;
    underruns = 0;
    {
        std::lock_guard<std::mutex> l (statusLock);
        statusText = "Loading neural models...";
    }
    startThread (juce::Thread::Priority::high);
}

void LiveEngine::setMicCustomCurve (const std::vector<CurvePoint>& pts)
{
    std::lock_guard<std::mutex> l (statusLock);
    for (auto& c : chains) c->getMic().setCustomCurve (pts);
}

void LiveEngine::resetTimeline() noexcept { resetRequest = audioPos; }

void LiveEngine::workerReset (int64_t from)
{
    readPos = from; workerBase = from; producedHost = 0;
    for (auto& c : chains) c->reset();
    for (auto& t : trips) t.reset();
    std::fill (fifoCount.begin(), fifoCount.end(), 0);
    outValidFrom.store (from, std::memory_order_release);
    outWritten.store (from, std::memory_order_release);
}

void LiveEngine::run()
{
   #if JUCE_WINDOWS
    // Ask MMCSS for "Pro Audio" scheduling (loaded dynamically, no import dependency)
    if (HMODULE avrt = LoadLibraryW (L"avrt.dll"))
    {
        using Fn = HANDLE (WINAPI*) (LPCWSTR, LPDWORD);
        if (auto fn = reinterpret_cast<Fn> (reinterpret_cast<void*> (GetProcAddress (avrt, "AvSetMmThreadCharacteristicsW"))))
        {
            DWORD idx = 0;
            fn (L"Pro Audio", &idx);
        }
    }
   #endif

    ChainConfig cfg; cfg.offline = false; cfg.preferGpu = gpu;
    juce::String st;
    for (int c = 0; c < numCh && ! threadShouldExit(); ++c)
    {
        juce::String s;
        chains[(size_t) c]->prepare (cfg, s);
        if (c == 0) st = s;
    }
    if (chains[0]->getLatency() != VocalChain::predictLatency (false))
        st << " [warning: latency mismatch]";
    {
        std::lock_guard<std::mutex> l (statusLock);
        statusText = st;
    }
    const int H = chains[0]->getBlockSize();
    // start processing from "now" so we do not chew through audio queued during model loading
    workerReset (std::max<int64_t> (0, inWritten.load (std::memory_order_acquire) - maxBlock));
    chainsReady = true;

    while (! threadShouldExit())
    {
        const int64_t rr = resetRequest.exchange (-1);
        if (rr >= 0) workerReset (std::max<int64_t> (0, rr - maxBlock));

        const int64_t w = inWritten.load (std::memory_order_acquire);
        const int64_t avail = w - readPos;
        if (avail <= 0) { wait (1); continue; }
        if (avail > ringSize / 2) { workerReset (w - maxBlock); continue; }   // fell far behind: resync

        const int n = (int) std::min<int64_t> (avail, kWorkerChunk);
        const ChainParams p = sharedParams.load();

        for (int c = 0; c < numCh; ++c)
        {
            auto& src = inRing[(size_t) c];
            auto& dst = scratchHost[(size_t) c];
            for (int i = 0; i < n; ++i) dst[(size_t) i] = src[(size_t) ((readPos + i) & ringMask)];
            const int m = trips[(size_t) c].toInternal (dst.data(), n, scratch48[(size_t) c].data(), (int) scratch48[(size_t) c].size());
            auto& f = fifo48[(size_t) c];
            std::copy (scratch48[(size_t) c].begin(), scratch48[(size_t) c].begin() + m, f.begin() + fifoCount[(size_t) c]);
            fifoCount[(size_t) c] += m;
        }
        readPos += n;

        while (fifoCount[0] >= H && ! threadShouldExit())
        {
            int produced = 0;
            for (int c = 0; c < numCh; ++c)
            {
                auto& f = fifo48[(size_t) c];
                auto& chain = *chains[(size_t) c];
                chain.setParams (p);
                chain.process (f.data(), out48[(size_t) c].data(), H);
                std::copy (f.begin() + H, f.begin() + fifoCount[(size_t) c], f.begin());
                fifoCount[(size_t) c] -= H;
                produced = trips[(size_t) c].toHost (out48[(size_t) c].data(), H, hostOut[(size_t) c].data(), (int) hostOut[(size_t) c].size());
            }
            for (int c = 0; c < numCh; ++c)
            {
                auto& ring = outRing[(size_t) c];
                const auto& ho = hostOut[(size_t) c];
                for (int i = 0; i < produced; ++i)
                {
                    const int64_t idx = workerBase + producedHost + i - rtLatency;
                    if (idx >= workerBase) ring[(size_t) (idx & ringMask)] = ho[(size_t) i];
                }
            }
            producedHost += produced;
            outWritten.store (workerBase + producedHost - rtLatency, std::memory_order_release);
            outputEvent.signal();
        }
    }
}

void LiveEngine::pushInput (const float* const* in, int nCh, int n) noexcept
{
    for (int c = 0; c < numCh; ++c)
    {
        const float* src = in[std::min (c, nCh - 1)];
        auto& ring = inRing[(size_t) c];
        for (int i = 0; i < n; ++i) ring[(size_t) ((audioPos + i) & ringMask)] = src[i];
    }
    audioPos += n;
    inWritten.store (audioPos, std::memory_order_release);
}

float LiveEngine::pullOutput (float* const* out, const float* const* dry, int nCh, int n, bool nonRealtime) noexcept
{
    const int64_t blockStart = audioPos - n;
    const int64_t start = blockStart - reportedLatency;
    const int64_t need = start + n;

    if (nonRealtime && chainsReady.load())
    {
        // Offline bounce: there is no real-time deadline, so wait for the worker (bounded).
        const auto t0 = juce::Time::getMillisecondCounter();
        while (outWritten.load (std::memory_order_acquire) < need && juce::Time::getMillisecondCounter() - t0 < 5000)
            outputEvent.wait (20);
    }
    const int64_t validFrom = std::max (outValidFrom.load (std::memory_order_acquire), start);
    const int64_t validTo = std::min (outWritten.load (std::memory_order_acquire), need);

    int fromWorker = 0;
    for (int c = 0; c < nCh; ++c)
    {
        const int rc = std::min (c, numCh - 1);
        const auto& ring = outRing[(size_t) rc];
        float* o = out[c];
        const float* d = dry[c];
        for (int i = 0; i < n; ++i)
        {
            const int64_t s = start + i;
            if (s >= validFrom && s < validTo) { o[i] = ring[(size_t) (s & ringMask)]; if (c == 0) ++fromWorker; }
            else o[i] = d[i];
        }
    }
    if (fromWorker < n && chainsReady.load() && start > outValidFrom.load() + 4 * maxBlock)
        underruns.fetch_add (1, std::memory_order_relaxed);
    return (float) fromWorker / (float) std::max (1, n);
}

juce::String LiveEngine::getStatusText() const { std::lock_guard<std::mutex> l (statusLock); return statusText; }
bool LiveEngine::isModelReady() const noexcept { std::lock_guard<std::mutex> l (statusLock); return chainsReady.load() && ! chains.empty() && chains[0]->getStatus().dfnReady.load(); }
bool LiveEngine::isReconModelReady() const noexcept { std::lock_guard<std::mutex> l (statusLock); return chainsReady.load() && ! chains.empty() && chains[0]->getStatus().reconModelReady.load(); }
float LiveEngine::getFallback() const noexcept { std::lock_guard<std::mutex> l (statusLock); float f = 0; if (chainsReady.load()) for (auto& c : chains) f = std::max (f, c->getStatus().fallback.load()); return f; }
float LiveEngine::getBreath() const noexcept { std::lock_guard<std::mutex> l (statusLock); return chainsReady.load() && ! chains.empty() ? chains[0]->getStatus().breath.load() : 0.0f; }
int64_t LiveEngine::getArtifactEvents() const noexcept
{
    std::lock_guard<std::mutex> l (statusLock);
    int64_t t = 0;
    if (! chainsReady.load()) return 0;
    for (auto& c : chains)
        for (auto* d : { &c->getDfnDetector(), &c->getRecDetector() })
            t += d->stats.nonFinite + d->stats.vocalLoss + d->stats.pitchDrift + d->stats.addedEnergy;
    return t;
}
} // namespace revoice

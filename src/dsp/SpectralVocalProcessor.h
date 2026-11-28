#pragma once
#include "Stft.h"
#include "PitchTracker.h"

namespace revoice
{
/**
    One STFT pass that implements the spectral DSP stages of REVOICE (all real processing):

    - De-Reverb   : late-reverberation spectral suppression (Lebart/Habets model) with blind T60
                    estimation from free-decay segments.
    - De-Harsh    : dynamic resonance suppression (bins above a 1/3-octave spectral envelope in
                    1.5-12 kHz) plus dynamic 2.5-7 kHz band control relative to the long-term balance.
    - Vocal Detail: slow adaptive matching EQ from the measured long-term vocal spectrum toward a
                    generic studio-vocal long-term spectrum (+/- limited, never boosts noise-only bands).
    - Harmonic Recovery: DSP bandwidth extension for band-limited recordings (detected cutoff), using
                    f0-aligned spectral band replication with phase-coherent frequency shifting.
    - Voice Identity guard: limits how far the neural stages may change the per-band level of
                    high-SNR vocal bands relative to the (declipped) input.

    Main and reference streams must be sample-aligned. Output latency = N - R samples.
*/
class SpectralVocalProcessor
{
public:
    struct Params
    {
        float deReverb = 0.0f, deHarsh = 0.0f, detail = 0.0f, harmonic = 0.0f, identity = 0.7f;
        bool identityGuard = true;   // disabled when there is no neural stage to guard
    };

    void prepare (int fftOrder, int hop);
    void reset();
    void setParams (const Params& p) noexcept { params = p; }
    void process (const float* main, const float* ref, float* out, int n, const PitchTracker::Result& refPitch) noexcept;
    int getLatency() const noexcept { return N - R; }
    int getHop() const noexcept { return R; }
    juce::String debugDetailCurve() const
    {
        juce::String s;
        for (int b = 0; b < nb; ++b)
            if (bandCenter[(size_t) b] >= 80.0f && bandCenter[(size_t) b] <= 3000.0f)
                s << (int) bandCenter[(size_t) b] << ":" << juce::String (detailGain[(size_t) b], 1) << "/" << juce::String (ltMain[(size_t) b], 1) << " ";
        return s;
    }

    float getEstimatedT60() const noexcept { return t60.load(); }
    float getDetectedCutoffHz() const noexcept { return cutoffHz.load(); }

private:
    void processFrame (const PitchTracker::Result& pitch) noexcept;
    void updateT60 (float frameDb) noexcept;
    void updateCutoff() noexcept;
    float bandToBin (const std::vector<float>& bandDb, int k) const noexcept;

    Params params;
    StftAnalyzer anaMain, anaRef;
    StftSynthesizer syn;
    int N = 512, R = 128, B = 257;
    float frameRate = 375.0f, binHz = 93.75f;

    std::vector<cfloat> Y, X;
    std::vector<float> P, Pr, S, gRev, harshRed, hopOut, Ldb, prefix;
    // reverb history (smoothed PSD) ring
    std::vector<float> sHist; int histFrames = 1, histPos = 0; int lateFrames = 1;

    // bands
    std::vector<int> bandStart, bandEnd; std::vector<float> bandCenter;
    std::vector<int> binB0; std::vector<float> binW;
    int nb = 0;
    std::vector<float> bandMain, bandRef, refFloor, ltMain, ltRef, detailGain, idCorr, tmpBand;
    std::vector<MinTracker> refFloorT;
    float harshLt = 0.0f; bool harshLtInit = false; float sibRed = 0.0f, aSib = 0.0f;
    float aDetail = 0.0f, aLt = 0.0f, aHarshLt = 0.0f, aIdAtt = 0.0f, aIdRel = 0.0f, aHarshAtt = 0.0f, aHarshRel = 0.0f, aRev = 0.0f, aPsd = 0.0f;

    // T60 estimation
    float prevDb = -120.0f; int decayLen = 0; float decayStartDb = 0.0f;
    std::vector<float> decayDb; std::vector<float> t60Cands; int t60CandPos = 0, t60CandCount = 0;
    std::atomic<float> t60 { 0.5f };

    // bandwidth extension
    std::atomic<float> cutoffHz { 24000.0f };
    int cutoffUpdateCounter = 0; int cutoffBin = 0; bool bweActive = false;
    double bwePhase = 0.0; std::vector<cfloat> Ysrc;
    int64_t activeFrames = 0;

    // per-call staging for hop-sized chunks
};
} // namespace revoice

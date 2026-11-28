#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include "Parameters.h"
#include "../engine/LiveEngine.h"
#include "../engine/OfflineRenderer.h"
#include "../dsp/Loudness.h"

namespace revoice
{
class RevoiceProcessor : public juce::AudioProcessor, private juce::Timer
{
public:
    RevoiceProcessor();
    ~RevoiceProcessor() override;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    using juce::AudioProcessor::processBlock;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "REVOICE"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override;
    int getCurrentProgram() override { return currentProgram; }
    void setCurrentProgram (int index) override;
    const juce::String getProgramName (int index) override;
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState apvts;

    // ---------------------------------------------------------------- offline workflow (message thread)
    enum class CaptureState { Idle, Armed, Recording, Captured };
    void captureToggle (bool syncToTransport);   // Capture / Stop
    void clearCapture();
    /** Use an existing recording instead of capturing: WAV/AIFF/FLAC/OGG/MP3, any rate (resampled). Message thread. */
    bool loadAudioFile (const juce::File& f, juce::String& err);
    juce::String getSourceName() const { return sourceName; }
    /** Writes the current reconstruction to a temp WAV for drag-and-drop into the DAW. */
    juce::File exportForDrag (juce::String& err);
    bool reconstruct (juce::String& why);        // starts the background render
    void cancelReconstruct() { renderer.cancel(); }
    void previewToggle();
    bool isPreviewing() const noexcept { return previewing.load(); }
    bool exportWav (const juce::File& f, bool alsoOriginal, juce::String& err);
    CaptureState getCaptureState() const noexcept { return captureState.load(); }
    double getCapturedSeconds() const noexcept;
    double getCaptureCapacitySeconds() const noexcept { return capacitySeconds; }
    bool hasProcessedResult() const noexcept { return processedReady.load(); }
    const OfflineRenderer& getRenderer() const noexcept { return renderer; }
    juce::String getLastReport() const { return lastReport; }
    bool loadCustomMicCurve (const juce::File& csv, juce::String& err);
    juce::String getCustomCurveName() const { return customCurveName; }
    /** Reference Match: measure an acapella you like (tone balance, sibilance, smoothness, pitch range).
        Only the measurements are kept (in the plugin state), never the audio. Message thread. */
    bool loadReference (const juce::File& f, juce::String& err);
    void clearReference();
    std::shared_ptr<const ReferenceProfile> getReference() const { return reference; }

    // ---------------------------------------------------------------- status for the UI
    LiveEngine& getLiveEngine() noexcept { return live; }
    float getLevelMatchDb() const noexcept { return levelMatchDb.load(); }
    float getInputLevelDb() const noexcept { return inLevel.load(); }
    float getOutputLevelDb() const noexcept { return outLevel.load(); }
    double getHostRate() const noexcept { return currentRate; }

private:
    void timerCallback() override;
    void pushCaptureChannels (const juce::AudioBuffer<float>& raw, int n) noexcept;
    float param (const char* id) const noexcept { return apvts.getRawParameterValue (id)->load(); }
    ChainParams currentChainParams() const noexcept;
    void renderPreview (juce::AudioBuffer<float>& wet, juce::AudioBuffer<float>& dryOut, int n, int64_t hostPos, bool hostPlaying) noexcept;

    LiveEngine live;
    OfflineRenderer renderer;
    double currentRate = 48000.0;
    int maxBlock = 512, numChannels = 2, latency = 0;
    int currentProgram = 0;

    juce::AudioBuffer<float> inScratch, dryScratch, procScratch;
    std::vector<DelayLine> dryDelay;
    juce::SmoothedValue<float> inGainSm, outGainSm, wetSm, matchGainSm;
    RunningLoudness loudA, loudB;
    std::atomic<float> levelMatchDb { 0.0f }, inLevel { -100.0f }, outLevel { -100.0f };

    // capture
    juce::AudioBuffer<float> capture;
    std::atomic<int> captureWritten { 0 };
    std::atomic<CaptureState> captureState { CaptureState::Idle };
    std::atomic<bool> syncTransport { false }, sawPlaying { false };
    std::atomic<int64_t> captureTimelineStart { -1 };
    double capacitySeconds = 300.0, captureRate = 48000.0;

    // processed result + preview
    juce::SpinLock resultLock;
    juce::AudioBuffer<float> processed;        // same length/rate as capture
    std::atomic<bool> processedReady { false }, previewing { false }, renderPending { false };
    int64_t previewPos = 0;
    float previewMatchDb = 0.0f;
    juce::String lastReport;
    juce::String customCurveName;
    juce::String sourceName;
    juce::String customCurveCsv;
    void setReference (std::shared_ptr<const ReferenceProfile> r);
    std::shared_ptr<const ReferenceProfile> reference;                    // message thread
    std::vector<std::shared_ptr<const ReferenceProfile>> refKeepAlive;    // never freed while a thread may use it
    std::atomic<const ReferenceProfile*> refRaw { nullptr };              // what the audio / render threads read
    bool wasRendering = false;
    bool lastGpu = false;
};
} // namespace revoice

#pragma once
#include "PluginProcessor.h"

namespace revoice
{
class RevoiceLookAndFeel : public juce::LookAndFeel_V4
{
public:
    RevoiceLookAndFeel();
    void drawRotarySlider (juce::Graphics&, int x, int y, int w, int h, float pos, float start, float end, juce::Slider&) override;
    juce::Colour accent { 0xff4fd1c5 }, bg { 0xff12151c }, panel { 0xff1b2029 }, text { 0xffe6e9ef }, dim { 0xff7d8596 };
};

class Knob : public juce::Component
{
public:
    Knob (juce::AudioProcessorValueTreeState& s, const char* id, const juce::String& label, const juce::String& tip);
    void resized() override;
    void setAvailable (bool ok, const juce::String& why);
    juce::Slider slider;
    juce::Label label;
private:
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> att;
    juce::String baseTip;
};

/** Drag the reconstruction out of the plugin onto the FL Studio playlist / browser. */
class DragOutHandle : public juce::Component
{
public:
    explicit DragOutHandle (RevoiceProcessor& p) : proc (p) { setMouseCursor (juce::MouseCursor::DraggingHandCursor); }
    void paint (juce::Graphics& g) override;
    void mouseDrag (const juce::MouseEvent&) override;
    void mouseUp (const juce::MouseEvent&) override { dragging = false; }
private:
    RevoiceProcessor& proc;
    bool dragging = false;
};

/** Reference Match drop zone: shows what was measured from the reference acapella. */
class ReferenceZone : public juce::Component, public juce::SettableTooltipClient
{
public:
    ReferenceZone (RevoiceProcessor& p, RevoiceLookAndFeel& l) : proc (p), lnf (l) {}
    void paint (juce::Graphics& g) override;
    bool hover = false;
private:
    RevoiceProcessor& proc;
    RevoiceLookAndFeel& lnf;
};

class RevoiceEditor : public juce::AudioProcessorEditor, public juce::FileDragAndDropTarget, private juce::Timer
{
public:
    bool isInterestedInFileDrag (const juce::StringArray& files) override;
    void filesDropped (const juce::StringArray& files, int, int) override;
    void fileDragEnter (const juce::StringArray& f, int x, int y) override { dropHover = true; fileDragMove (f, x, y); repaint(); }
    void fileDragMove (const juce::StringArray&, int x, int y) override
    {
        const bool r = refZone.getBounds().contains (x, y);
        if (r != refZone.hover) { refZone.hover = r; repaint(); refZone.repaint(); }
    }
    void fileDragExit (const juce::StringArray&) override { dropHover = false; refZone.hover = false; repaint(); refZone.repaint(); }
    void paintOverChildren (juce::Graphics&) override;
    explicit RevoiceEditor (RevoiceProcessor&);
    ~RevoiceEditor() override;
    void paint (juce::Graphics&) override;
    void resized() override;
private:
    void timerCallback() override;
    void refreshPresets();
    RevoiceProcessor& proc;
    RevoiceLookAndFeel lnf;
    using BA = juce::AudioProcessorValueTreeState::ButtonAttachment;
    using CA = juce::AudioProcessorValueTreeState::ComboBoxAttachment;

    std::vector<std::unique_ptr<Knob>> knobs;
    Knob* aiKnob = nullptr; Knob* noiseKnob = nullptr;
    juce::TextButton modeBtn[3];
    juce::ComboBox presetBox, micBox;
    juce::TextButton savePreset { "Save" }, loadCsv { "Load measured CSV..." };
    juce::TextButton aBtn { "A  original" }, bBtn { "B  REVOICE" };
    juce::ToggleButton levelMatch { "Level-matched" }, gpu { "Use GPU (CUDA)" }, monitor { "Live monitor" },
                       syncTransport { "Sync to transport" }, alsoOriginal { "Also export original" },
                       superRes { "Super-resolution" }, generative { "Generative stage (experimental)" };
    std::unique_ptr<BA> lmAtt, gpuAtt, monAtt, srAtt, genAtt, abAtt;
    std::unique_ptr<CA> micAtt, strengthAtt;
    juce::ComboBox strengthBox;
    juce::Label strengthLabel;
    juce::ToggleButton abHidden;
    void loadFile (const juce::File& f);
    bool dropHover = false;
    juce::TextButton loadBtn { "Load file..." };
    ReferenceZone refZone { proc, lnf };
    juce::TextButton refLoadBtn { "Load reference..." }, refClearBtn { "Clear" };
    juce::Slider refAmount;
    juce::Label refLabel;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> refAtt;
    void loadReference (const juce::File& f);
    const ReferenceProfile* shownRef = nullptr;
    DragOutHandle dragOut { proc };
    juce::TextButton captureBtn { "Capture" }, reconBtn { "Reconstruct" }, previewBtn { "Preview" }, exportBtn { "Export WAV" }, clearBtn { "Clear" };
    double progressValue = 0.0;
    juce::ProgressBar progress { progressValue };
    juce::Label statusLabel, workflowLabel, matchLabel, latencyLabel;
    juce::TextEditor report;
    std::unique_ptr<juce::FileChooser> chooser;
    juce::Rectangle<int> knobArea, sideArea, workflowArea, footerArea;
    float breathMeter = 0, fallbackMeter = 0;
};
} // namespace revoice

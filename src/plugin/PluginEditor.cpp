#include "PluginEditor.h"
#include "Presets.h"

namespace revoice
{
// ---------------------------------------------------------------- look and feel
RevoiceLookAndFeel::RevoiceLookAndFeel()
{
    setColour (juce::ResizableWindow::backgroundColourId, bg);
    setColour (juce::Slider::rotarySliderFillColourId, accent);
    setColour (juce::Slider::textBoxTextColourId, text);
    setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
    setColour (juce::Label::textColourId, text);
    setColour (juce::TextButton::buttonColourId, panel.brighter (0.08f));
    setColour (juce::TextButton::buttonOnColourId, accent.darker (0.3f));
    setColour (juce::TextButton::textColourOffId, text);
    setColour (juce::TextButton::textColourOnId, juce::Colours::black);
    setColour (juce::ComboBox::backgroundColourId, panel.brighter (0.08f));
    setColour (juce::ComboBox::textColourId, text);
    setColour (juce::ComboBox::outlineColourId, panel.brighter (0.2f));
    setColour (juce::PopupMenu::backgroundColourId, panel);
    setColour (juce::ToggleButton::textColourId, text);
    setColour (juce::ToggleButton::tickColourId, accent);
    setColour (juce::TextEditor::backgroundColourId, panel.darker (0.2f));
    setColour (juce::TextEditor::textColourId, dim.brighter (0.4f));
    setColour (juce::TextEditor::outlineColourId, panel.brighter (0.15f));
    setColour (juce::ProgressBar::foregroundColourId, accent);
    setColour (juce::ProgressBar::backgroundColourId, panel.darker (0.3f));
}

void RevoiceLookAndFeel::drawRotarySlider (juce::Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, juce::Slider& s)
{
    const auto b = juce::Rectangle<int> (x, y, w, h).toFloat().reduced (6.0f);
    const float r = std::min (b.getWidth(), b.getHeight()) * 0.5f;
    const auto c = b.getCentre();
    const float ang = a0 + pos * (a1 - a0);
    const bool on = s.isEnabled();
    juce::Path track; track.addCentredArc (c.x, c.y, r - 3, r - 3, 0, a0, a1, true);
    g.setColour (panel.brighter (0.25f)); g.strokePath (track, juce::PathStrokeType (4.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    juce::Path val; val.addCentredArc (c.x, c.y, r - 3, r - 3, 0, a0, ang, true);
    g.setColour (on ? accent : dim.darker (0.4f)); g.strokePath (val, juce::PathStrokeType (4.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    g.setColour (on ? panel.brighter (0.12f) : panel);
    g.fillEllipse (c.x - r + 9, c.y - r + 9, (r - 9) * 2, (r - 9) * 2);
    juce::Path ptr; ptr.addRoundedRectangle (-1.5f, -(r - 10), 3.0f, r * 0.45f, 1.5f);
    g.setColour (on ? text : dim);
    g.fillPath (ptr, juce::AffineTransform::rotation (ang).translated (c.x, c.y));
}

// ---------------------------------------------------------------- knob
Knob::Knob (juce::AudioProcessorValueTreeState& s, const char* id, const juce::String& text, const juce::String& tip) : baseTip (tip)
{
    slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
    slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 70, 16);
    slider.setTooltip (tip);
    addAndMakeVisible (slider);
    label.setText (text, juce::dontSendNotification);
    label.setJustificationType (juce::Justification::centred);
    label.setFont (juce::FontOptions (13.0f, juce::Font::bold));
    addAndMakeVisible (label);
    att = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (s, id, slider);
}
void Knob::resized()
{
    auto b = getLocalBounds();
    label.setBounds (b.removeFromTop (18));
    slider.setBounds (b);
}
void Knob::setAvailable (bool ok, const juce::String& why)
{
    if (slider.isEnabled() != ok) slider.setEnabled (ok);
    slider.setTooltip (ok ? baseTip : baseTip + "\n\nUnavailable: " + why);
    label.setColour (juce::Label::textColourId, ok ? juce::Colour (0xffe6e9ef) : juce::Colour (0xff7d8596));
}

// ---------------------------------------------------------------- drag out
void DragOutHandle::paint (juce::Graphics& g)
{
    const bool ok = proc.hasProcessedResult();
    auto r = getLocalBounds().toFloat().reduced (2.0f);
    g.setColour (ok ? juce::Colour (0xff4fd1c5).withAlpha (0.18f) : juce::Colour (0xff2a3140));
    g.fillRoundedRectangle (r, 6.0f);
    g.setColour (ok ? juce::Colour (0xff4fd1c5) : juce::Colour (0xff7d8596));
    g.drawRoundedRectangle (r, 6.0f, 1.2f);
    g.setFont (juce::FontOptions (12.5f, juce::Font::bold));
    g.drawText (ok ? juce::String (juce::CharPointer_UTF8 ("\xe2\x87\xb1  Drag result into FL")) : juce::String ("Drag out (reconstruct first)"),
                getLocalBounds(), juce::Justification::centred);
}

void DragOutHandle::mouseDrag (const juce::MouseEvent& e)
{
    if (dragging || ! proc.hasProcessedResult() || e.getDistanceFromDragStart() < 6) return;
    dragging = true;
    juce::String err;
    auto f = proc.exportForDrag (err);
    if (f == juce::File()) { juce::AlertWindow::showMessageBoxAsync (juce::MessageBoxIconType::WarningIcon, "REVOICE", err); return; }
    juce::DragAndDropContainer::performExternalDragDropOfFiles ({ f.getFullPathName() }, false, this, [this] { dragging = false; });
}

// ---------------------------------------------------------------- file drop
static bool isAudioFile (const juce::String& path)
{
    const auto ext = juce::File (path).getFileExtension().toLowerCase();
    return ext == ".wav" || ext == ".aif" || ext == ".aiff" || ext == ".flac" || ext == ".ogg" || ext == ".mp3";
}

bool RevoiceEditor::isInterestedInFileDrag (const juce::StringArray& files)
{
    for (auto& f : files) if (isAudioFile (f)) return true;
    return false;
}

void RevoiceEditor::filesDropped (const juce::StringArray& files, int x, int y)
{
    dropHover = false;
    const bool toRef = refZone.getBounds().contains (x, y);
    refZone.hover = false;
    repaint();
    for (auto& f : files)
        if (isAudioFile (f)) { if (toRef) loadReference (juce::File (f)); else loadFile (juce::File (f)); break; }
}

void RevoiceEditor::loadReference (const juce::File& f)
{
    juce::String err;
    if (! proc.loadReference (f, err))
        juce::AlertWindow::showMessageBoxAsync (juce::MessageBoxIconType::WarningIcon, "REVOICE", err);
    refZone.repaint();
}

void ReferenceZone::paint (juce::Graphics& g)
{
    auto r = getLocalBounds().toFloat().reduced (1.0f);
    const auto ref = proc.getReference();
    g.setColour (hover ? lnf.accent.withAlpha (0.25f) : lnf.bg);
    g.fillRoundedRectangle (r, 6.0f);
    g.setColour (hover || ref != nullptr ? lnf.accent : lnf.dim);
    const float dash[] = { 5.0f, 4.0f };
    juce::Path p; p.addRoundedRectangle (r, 6.0f);
    if (ref == nullptr) { juce::PathStrokeType (1.2f).createDashedStroke (p, p, dash, 2); g.fillPath (p); }
    else g.strokePath (p, juce::PathStrokeType (1.2f));
    auto t = getLocalBounds().reduced (8, 4);
    if (ref == nullptr)
    {
        g.setFont (juce::FontOptions (12.0f, juce::Font::bold));
        g.drawText (hover ? "Drop to use as reference" : "Drop a reference acapella here", t.removeFromTop (t.getHeight() / 2), juce::Justification::centredBottom);
        g.setColour (lnf.dim); g.setFont (juce::FontOptions (10.5f));
        g.drawText ("matches tone, de-essing & smoothness", t, juce::Justification::centredTop);
        return;
    }
    g.setColour (lnf.text); g.setFont (juce::FontOptions (12.0f, juce::Font::bold));
    g.drawFittedText ("Ref: " + ref->name, t.removeFromTop (t.getHeight() / 2), juce::Justification::centredLeft, 1);
    int top = ReferenceProfile::kBands - 1;
    while (top > 0 && ! ref->valid[(size_t) top]) --top;
    g.setColour (lnf.dim); g.setFont (juce::FontOptions (10.5f));
    g.drawFittedText ((ref->f0 > 0 ? juce::String (ref->f0, 0) + " Hz voice  " : juce::String())
                      + "crest " + juce::String (ref->crestDb, 1) + " dB  top " + juce::String (ReferenceProfile::bandCentres()[top] / 1000.0f, 1) + " kHz",
                      t, juce::Justification::centredLeft, 1);
}

void RevoiceEditor::loadFile (const juce::File& f)
{
    juce::String err;
    if (! proc.loadAudioFile (f, err))
        juce::AlertWindow::showMessageBoxAsync (juce::MessageBoxIconType::WarningIcon, "REVOICE", err);
}

void RevoiceEditor::paintOverChildren (juce::Graphics& g)
{
    if (! dropHover) return;
    g.setColour (juce::Colour (0xcc12151c));
    if (refZone.hover)
    {
        // dim everything except the reference zone
        juce::RectangleList<int> rl (getLocalBounds()); rl.subtract (refZone.getBounds().expanded (6));
        g.fillRectList (rl);
        g.setColour (lnf.accent);
        g.drawRoundedRectangle (refZone.getBounds().expanded (4).toFloat(), 8.0f, 2.5f);
        g.setFont (juce::FontOptions (22.0f, juce::Font::bold));
        g.drawText ("Drop here to match this vocal's sound", getLocalBounds().withTrimmedRight (280), juce::Justification::centred);
        return;
    }
    g.fillAll();
    auto r = getLocalBounds().toFloat().reduced (24.0f);
    g.setColour (lnf.accent);
    const float dash[] = { 10.0f, 6.0f };
    juce::Path p; p.addRoundedRectangle (r, 14.0f);
    juce::PathStrokeType (2.5f).createDashedStroke (p, p, dash, 2);
    g.fillPath (p);
    g.setFont (juce::FontOptions (26.0f, juce::Font::bold));
    g.drawText ("Drop vocal to reconstruct", r, juce::Justification::centred);
}

// ---------------------------------------------------------------- editor
RevoiceEditor::RevoiceEditor (RevoiceProcessor& p) : juce::AudioProcessorEditor (p), proc (p)
{
    setLookAndFeel (&lnf);
    auto& s = proc.apvts;
    struct K { const char* id; const char* name; const char* tip; };
    const K defs[] = {
        { pid::aiRecon,  "AI Reconstruction", "Blend of the neural reconstruction (REVOICE model in Live/Studio, ClearerVoice-Studio in Deep Restore) over the denoised path." },
        { pid::noise,    "Noise Removal",     "DeepFilterNet3 neural noise suppression depth. 0 % leaves the recording untouched." },
        { pid::deReverb, "De-Reverb",         "Late-reverberation spectral suppression with blind T60 estimation." },
        { pid::deClip,   "De-Clipping",       "Detects clipped plateaus and re-estimates them with least-squares AR interpolation." },
        { pid::deHarsh,  "De-Harsh",          "Dynamic resonance and 2.5-7 kHz harshness control." },
        { pid::detail,   "Vocal Detail",      "Slow adaptive matching EQ toward a studio-vocal long-term spectrum (never lifts noise-only bands)." },
        { pid::harmonic, "Harmonic Recovery", "Rebuilds missing top end on band-limited recordings (f0-aligned band replication)." },
        { pid::identity, "Voice Identity",    "Limits how far neural stages may change the level of strong vocal bands versus your recording." },
        { pid::breath,   "Breath Preservation", "Keeps breaths: caps noise suppression on detected breaths." },
        { pid::leveler,  "Leveler", "Rides every phrase to the same loudness (-18 LUFS), then gentle 3:1 compression and a -1 dB peak limiter. Studio/Deep use look-ahead levelling over the whole take." },
        { pid::inGain,   "Input",  "Input gain (applied before processing; captures store the raw input)." },
        { pid::outGain,  "Output", "Output gain." },
        { pid::dryWet,   "Dry/Wet", "Time-aligned mix of the original and processed signal." },
    };
    for (auto& d : defs)
    {
        knobs.push_back (std::make_unique<Knob> (s, d.id, d.name, d.tip));
        addAndMakeVisible (*knobs.back());
    }
    aiKnob = knobs[0].get(); noiseKnob = knobs[1].get();

    const char* modes[] = { "Live", "Studio", "Deep Restore" };
    for (int i = 0; i < 3; ++i)
    {
        modeBtn[i].setButtonText (modes[i]);
        modeBtn[i].setClickingTogglesState (false);
        modeBtn[i].onClick = [this, i] { if (auto* pm = proc.apvts.getParameter (pid::mode)) pm->setValueNotifyingHost (pm->convertTo0to1 ((float) i)); };
        addAndMakeVisible (modeBtn[i]);
    }
    modeBtn[0].setTooltip ("Low-latency restoration while recording (DeepFilterNet3 + DSP on a background thread).");
    modeBtn[1].setTooltip ("Capture a take, then reconstruct it offline with higher-quality settings.");
    modeBtn[2].setTooltip ("Capture, then reconstruct with ClearerVoice-Studio on your GPU via the local Python engine.");

    refreshPresets();
    presetBox.onChange = [this]
    {
        const int id = presetBox.getSelectedId();
        const int nf = (int) factoryPresets().size();
        if (id >= 1 && id <= nf) proc.setCurrentProgram (id - 1);
        else if (id > 1000) { auto files = listUserPresets(); const int k = id - 1001; if (k < files.size()) loadUserPreset (proc.apvts, files[k]); }
    };
    addAndMakeVisible (presetBox);
    savePreset.onClick = [this]
    {
        auto* w = new juce::AlertWindow ("Save preset", "Preset name:", juce::MessageBoxIconType::NoIcon);
        w->addTextEditor ("name", "My preset");
        w->addButton ("Save", 1); w->addButton ("Cancel", 0);
        w->enterModalState (true, juce::ModalCallbackFunction::create ([this, w] (int r)
        {
            if (r == 1) { saveUserPreset (proc.apvts, w->getTextEditorContents ("name")); refreshPresets(); }
        }), true);
    };
    addAndMakeVisible (savePreset);

    micBox.addItemList (micProfileNames(), 1);
    micAtt = std::make_unique<CA> (s, pid::mic, micBox);
    micBox.setTooltip ("Character approximations of microphone classes (target response curves), not emulations of specific models. Load a measured response CSV for an exact curve.");
    addAndMakeVisible (micBox);
    strengthBox.addItemList ({ "Normal", "Strong", "Maximum" }, 1);
    strengthAtt = std::make_unique<CA> (s, pid::strength, strengthBox);
    strengthBox.setTooltip ("How hard the AI reconstructs.\nStrong: relaxes the Voice Identity guard, adds a second enhancement pass (Deep Restore) "
                            "and an extra DeepFilterNet3 pass on the result (Studio/Deep).\nMaximum: identity guard relaxed further and the "
                            "generative stage switched on (if installed). Pitch and artifact checks always stay on.");
    strengthLabel.setText ("Strength", juce::dontSendNotification);
    strengthLabel.setFont (juce::FontOptions (12.5f, juce::Font::bold));
    addAndMakeVisible (strengthBox); addAndMakeVisible (strengthLabel);
    loadCsv.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> ("Measured response (frequency Hz, dB)", juce::File(), "*.csv;*.txt");
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles, [this] (const juce::FileChooser& fc)
        {
            if (fc.getResult() == juce::File()) return;
            juce::String err;
            if (! proc.loadCustomMicCurve (fc.getResult(), err))
                juce::AlertWindow::showMessageBoxAsync (juce::MessageBoxIconType::WarningIcon, "REVOICE", err);
        });
    };
    addAndMakeVisible (loadCsv);

    // ---- Reference Match
    refLabel.setText ("REFERENCE MATCH", juce::dontSendNotification);
    refLabel.setFont (juce::FontOptions (11.0f, juce::Font::bold));
    refLabel.setColour (juce::Label::textColourId, lnf.dim);
    refZone.setTooltip ("Drop an acapella whose sound you like. REVOICE measures its tone balance, sibilance, peak-to-average ratio, "
                        "pitch range and bandwidth (only these numbers are kept, never the audio) and matches your vocal to it: "
                        "adaptive EQ (all modes), de-essing (all modes) and smoothness compression (Studio / Deep Restore). "
                        "No effects, no pitch changes. Drop anywhere else to load the take itself.");
    refLoadBtn.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> ("Reference acapella to match", juce::File(), "*.wav;*.aif;*.aiff;*.flac;*.ogg;*.mp3");
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles, [this] (const juce::FileChooser& fc)
        {
            if (fc.getResult() != juce::File()) loadReference (fc.getResult());
        });
    };
    refClearBtn.onClick = [this] { proc.clearReference(); refZone.repaint(); };
    refAmount.setSliderStyle (juce::Slider::LinearHorizontal);
    refAmount.setTextBoxStyle (juce::Slider::TextBoxRight, false, 52, 20);
    refAmount.setTooltip ("How far to move toward the reference (0 % = off).");
    refAtt = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (s, pid::refMatch, refAmount);
    for (juce::Component* c : { (juce::Component*) &refLabel, (juce::Component*) &refZone, (juce::Component*) &refLoadBtn,
                                (juce::Component*) &refClearBtn, (juce::Component*) &refAmount })
        addAndMakeVisible (c);

    aBtn.onClick = [this] { if (auto* pm = proc.apvts.getParameter (pid::abSelect)) pm->setValueNotifyingHost (1.0f); };
    bBtn.onClick = [this] { if (auto* pm = proc.apvts.getParameter (pid::abSelect)) pm->setValueNotifyingHost (0.0f); };
    for (auto* b : { &aBtn, &bBtn }) addAndMakeVisible (*b);
    lmAtt = std::make_unique<BA> (s, pid::levelMatch, levelMatch);
    gpuAtt = std::make_unique<BA> (s, pid::useGpu, gpu);
    monAtt = std::make_unique<BA> (s, pid::monitor, monitor);
    srAtt = std::make_unique<BA> (s, pid::superRes, superRes);
    genAtt = std::make_unique<BA> (s, pid::generative, generative);
    generative.setTooltip ("Optional generative restorer for severely degraded takes. Output is accepted only where pitch and voice-identity checks pass. See docs/GENERATIVE_EVAL.md.");
    gpu.setTooltip ("Use the CUDA execution provider (NVIDIA). Falls back to CPU automatically. Streaming Live models are usually faster on CPU.");
    for (auto* b : { &levelMatch, &gpu, &monitor, &syncTransport, &alsoOriginal, &superRes, &generative }) addAndMakeVisible (*b);
    alsoOriginal.setToggleState (true, juce::dontSendNotification);

    loadBtn.setTooltip ("Use an existing vocal recording (WAV, AIFF, FLAC, OGG, MP3) instead of capturing. You can also just drag the file onto the plugin.");
    loadBtn.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> ("Load a vocal recording", juce::File(), "*.wav;*.aif;*.aiff;*.flac;*.ogg;*.mp3");
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                              [this] (const juce::FileChooser& fc) { if (fc.getResult() != juce::File()) loadFile (fc.getResult()); });
    };
    addAndMakeVisible (loadBtn);
    addAndMakeVisible (dragOut);
    captureBtn.onClick = [this] { proc.captureToggle (syncTransport.getToggleState()); };
    clearBtn.onClick = [this] { proc.clearCapture(); };
    reconBtn.onClick = [this]
    {
        juce::String why;
        if (! proc.reconstruct (why)) juce::AlertWindow::showMessageBoxAsync (juce::MessageBoxIconType::InfoIcon, "REVOICE", why);
    };
    previewBtn.onClick = [this] { proc.previewToggle(); };
    exportBtn.onClick = [this]
    {
        chooser = std::make_unique<juce::FileChooser> ("Export reconstructed vocal",
            juce::File::getSpecialLocation (juce::File::userMusicDirectory).getChildFile ((proc.getSourceName().isNotEmpty() ? proc.getSourceName() + "_REVOICE" : juce::String ("REVOICE")) + ".wav"), "*.wav");
        chooser->launchAsync (juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::warnAboutOverwriting, [this] (const juce::FileChooser& fc)
        {
            auto f = fc.getResult();
            if (f == juce::File()) return;
            juce::String err;
            if (! proc.exportWav (f.withFileExtension ("wav"), alsoOriginal.getToggleState(), err))
                juce::AlertWindow::showMessageBoxAsync (juce::MessageBoxIconType::WarningIcon, "REVOICE", err);
        });
    };
    for (auto* b : { &captureBtn, &reconBtn, &previewBtn, &exportBtn, &clearBtn }) addAndMakeVisible (*b);
    addAndMakeVisible (progress);

    for (auto* l : { &statusLabel, &workflowLabel, &matchLabel, &latencyLabel })
    {
        l->setFont (juce::FontOptions (12.0f));
        l->setColour (juce::Label::textColourId, lnf.dim.brighter (0.3f));
        addAndMakeVisible (*l);
    }
    report.setMultiLine (true); report.setReadOnly (true); report.setScrollbarsShown (true);
    report.setFont (juce::FontOptions (11.5f));
    addAndMakeVisible (report);

    setResizable (true, true);
    setResizeLimits (900, 740, 1600, 1200);
    setSize (980, 760);
    startTimerHz (15);
}

RevoiceEditor::~RevoiceEditor() { stopTimer(); setLookAndFeel (nullptr); }

void RevoiceEditor::refreshPresets()
{
    presetBox.clear (juce::dontSendNotification);
    int id = 1;
    for (auto& p : factoryPresets()) presetBox.addItem (p.name, id++);
    auto files = listUserPresets();
    if (! files.isEmpty()) presetBox.addSeparator();
    for (int i = 0; i < files.size(); ++i) presetBox.addItem (files[i].getFileNameWithoutExtension(), 1001 + i);
    presetBox.setText ("Presets", juce::dontSendNotification);
}

void RevoiceEditor::paint (juce::Graphics& g)
{
    g.fillAll (lnf.bg);
    auto b = getLocalBounds();
    auto head = b.removeFromTop (56);
    g.setColour (lnf.text);
    g.setFont (juce::FontOptions (24.0f, juce::Font::bold));
    g.drawText ("REVOICE", head.removeFromLeft (150).withTrimmedLeft (18), juce::Justification::centredLeft);
    g.setColour (lnf.dim);
    g.setFont (juce::FontOptions (13.0f));
    g.drawText ("AI Vocal Reconstruction", head.removeFromLeft (200), juce::Justification::centredLeft);

    for (auto r : { knobArea, sideArea, workflowArea, footerArea })
    {
        g.setColour (lnf.panel);
        g.fillRoundedRectangle (r.toFloat(), 8.0f);
    }
    // meters in the footer
    auto m = footerArea.reduced (12, 8).removeFromRight (220);
    auto row = [&] (const juce::String& name, float v, juce::Colour c)
    {
        auto r = m.removeFromTop (18);
        g.setColour (lnf.dim); g.setFont (juce::FontOptions (11.0f));
        g.drawText (name, r.removeFromLeft (80), juce::Justification::centredLeft);
        g.setColour (lnf.panel.brighter (0.2f)); g.fillRoundedRectangle (r.toFloat().reduced (0, 4), 3.0f);
        g.setColour (c); g.fillRoundedRectangle (r.toFloat().reduced (0, 4).withWidth ((float) r.getWidth() * clampv (v, 0.0f, 1.0f)), 3.0f);
    };
    row ("Breath", breathMeter, lnf.accent);
    row ("Fallback", fallbackMeter, juce::Colour (0xfff6ad55));
    row ("In", clampv ((proc.getInputLevelDb() + 60.0f) / 60.0f, 0.0f, 1.0f), lnf.accent.withAlpha (0.7f));
    row ("Out", clampv ((proc.getOutputLevelDb() + 60.0f) / 60.0f, 0.0f, 1.0f), lnf.accent.withAlpha (0.7f));
}

void RevoiceEditor::resized()
{
    auto b = getLocalBounds();
    auto head = b.removeFromTop (56).reduced (12, 12);
    head.removeFromLeft (340);
    presetBox.setBounds (head.removeFromRight (190)); head.removeFromRight (6);
    savePreset.setBounds (head.removeFromRight (56)); head.removeFromRight (16);
    for (int i = 2; i >= 0; --i) { modeBtn[i].setBounds (head.removeFromRight (i == 2 ? 110 : 80)); head.removeFromRight (4); }

    b = b.reduced (12, 0);
    footerArea = b.removeFromBottom (90); b.removeFromBottom (8);
    workflowArea = b.removeFromBottom (150); b.removeFromBottom (8);
    sideArea = b.removeFromRight (250); b.removeFromRight (8);
    knobArea = b;

    // 10 main knobs in a 5 + 5 grid
    auto ka = knobArea.reduced (8);
    const int rowH = ka.getHeight() / 2;
    for (int r = 0; r < 2; ++r)
    {
        auto row = ka.removeFromTop (rowH);
        const int count = 5;
        const int w = row.getWidth() / 5;
        for (int i = 0; i < count; ++i) knobs[(size_t) (r * 5 + i)]->setBounds (row.removeFromLeft (w).reduced (4));
    }
    auto sa = sideArea.reduced (10);
    auto gains = sa.removeFromTop (108);
    const int gw = gains.getWidth() / 3;
    for (int i = 10; i < 13; ++i) knobs[(size_t) i]->setBounds (gains.removeFromLeft (gw).reduced (2));
    sa.removeFromTop (6);
    micBox.setBounds (sa.removeFromTop (26)); sa.removeFromTop (4);
    loadCsv.setBounds (sa.removeFromTop (24)); sa.removeFromTop (6);
    auto ab = sa.removeFromTop (30);
    aBtn.setBounds (ab.removeFromLeft (ab.getWidth() / 2).reduced (2)); bBtn.setBounds (ab.reduced (2));
    levelMatch.setBounds (sa.removeFromTop (24));
    matchLabel.setBounds (sa.removeFromTop (18));
    gpu.setBounds (sa.removeFromTop (24));
    auto st = sa.removeFromTop (26);
    strengthLabel.setBounds (st.removeFromLeft (70));
    strengthBox.setBounds (st);
    sa.removeFromTop (8);
    refLabel.setBounds (sa.removeFromTop (16));
    refZone.setBounds (sa.removeFromTop (44)); sa.removeFromTop (4);
    auto rb = sa.removeFromTop (24);
    refClearBtn.setBounds (rb.removeFromRight (56)); rb.removeFromRight (4);
    refLoadBtn.setBounds (rb); sa.removeFromTop (4);
    refAmount.setBounds (sa.removeFromTop (24));

    auto wa = workflowArea.reduced (10);
    auto btns = wa.removeFromTop (30);
    for (auto* bt : { &loadBtn, &captureBtn, &reconBtn, &previewBtn, &exportBtn, &clearBtn }) { bt->setBounds (btns.removeFromLeft (104).reduced (2)); }
    btns.removeFromLeft (6);
    dragOut.setBounds (btns.removeFromLeft (190).reduced (2));
    auto opt = wa.removeFromTop (24);
    syncTransport.setBounds (opt.removeFromLeft (150));
    monitor.setBounds (opt.removeFromLeft (110));
    alsoOriginal.setBounds (opt.removeFromLeft (160));
    superRes.setBounds (opt.removeFromLeft (150));
    generative.setBounds (opt.removeFromLeft (260));
    workflowLabel.setBounds (wa.removeFromTop (18));
    progress.setBounds (wa.removeFromTop (14).reduced (2, 0)); wa.removeFromTop (4);
    report.setBounds (wa);

    auto fa = footerArea.reduced (12, 8);
    fa.removeFromRight (230);
    latencyLabel.setBounds (fa.removeFromTop (20));
    statusLabel.setBounds (fa);
}

void RevoiceEditor::timerCallback()
{
    const auto mode = (ProcessingMode) (int) proc.apvts.getRawParameterValue (pid::mode)->load();
    for (int i = 0; i < 3; ++i) modeBtn[i].setToggleState ((int) mode == i, juce::dontSendNotification);
    const bool listenA = proc.apvts.getRawParameterValue (pid::abSelect)->load() > 0.5f;
    aBtn.setToggleState (listenA, juce::dontSendNotification);
    bBtn.setToggleState (! listenA, juce::dontSendNotification);

    {
        const auto* cur = proc.getReference().get();
        if (cur != shownRef) { shownRef = cur; refZone.repaint(); }
        refAmount.setEnabled (cur != nullptr); refClearBtn.setEnabled (cur != nullptr);
    }
    auto& live = proc.getLiveEngine();
    const bool dfnReady = live.isModelReady();
    noiseKnob->setAvailable (dfnReady, "DeepFilterNet3 model or ONNX Runtime not loaded (see status).");
    juce::String recWhy;
    bool recOk = false;
    if (mode == ProcessingMode::DeepRestore) recOk = DeepRestoreClient::isAvailable (recWhy);
    else
    {
        const bool strongStudio = mode == ProcessingMode::Studio && (int) proc.apvts.getRawParameterValue (pid::strength)->load() >= 1 && dfnReady;
        recOk = live.isReconModelReady() || strongStudio;
        recWhy = "Needs a trained REVOICE model, Deep Restore, or Studio mode with Strength set to Strong/Maximum.";
    }
    aiKnob->setAvailable (recOk, recWhy);

    const bool offline = mode != ProcessingMode::Live;
    for (juce::Component* c : { (juce::Component*) &captureBtn, (juce::Component*) &reconBtn, (juce::Component*) &previewBtn, (juce::Component*) &exportBtn,
                                (juce::Component*) &clearBtn, (juce::Component*) &syncTransport, (juce::Component*) &monitor, (juce::Component*) &alsoOriginal })
        c->setEnabled (offline);
    superRes.setEnabled (mode == ProcessingMode::DeepRestore);
    generative.setEnabled (mode == ProcessingMode::DeepRestore);

    const auto cs = proc.getCaptureState();
    captureBtn.setButtonText (cs == RevoiceProcessor::CaptureState::Recording ? "Stop" : cs == RevoiceProcessor::CaptureState::Armed ? "Armed (Stop)" : "Capture");
    captureBtn.setToggleState (cs == RevoiceProcessor::CaptureState::Recording || cs == RevoiceProcessor::CaptureState::Armed, juce::dontSendNotification);
    previewBtn.setButtonText (proc.isPreviewing() ? "Stop Preview" : "Preview");
    previewBtn.setEnabled (offline && proc.hasProcessedResult());
    dragOut.repaint();
    exportBtn.setEnabled (offline && proc.hasProcessedResult());

    const auto& r = proc.getRenderer();
    const bool running = r.getState() == OfflineRenderer::State::Running;
    progressValue = running ? r.getProgress() : (proc.hasProcessedResult() ? 1.0 : 0.0);
    reconBtn.setEnabled (offline && ! running && cs == RevoiceProcessor::CaptureState::Captured);
    workflowLabel.setText ((proc.getSourceName().isNotEmpty() ? proc.getSourceName() + ": " : juce::String ("Captured ")) + juce::String (proc.getCapturedSeconds(), 1) + " s / " + juce::String ((int) proc.getCaptureCapacitySeconds()) + " s"
                           + (running ? "  -  " + r.getMessage() : juce::String()), juce::dontSendNotification);
    const auto rep = proc.getLastReport();
    if (rep != report.getText()) report.setText (rep, false);

    const double ms = 1000.0 * live.getLatencySamples() / std::max (1.0, proc.getHostRate());
    latencyLabel.setText ("Latency reported to host: " + juce::String (live.getLatencySamples()) + " samples (" + juce::String (ms, 1) + " ms)   |   artifact fallbacks: "
                          + juce::String ((juce::int64) live.getArtifactEvents()) + "   |   worker underruns: " + juce::String ((juce::int64) live.getUnderruns()),
                          juce::dontSendNotification);
    auto& ort = OrtRuntime::get();
    statusLabel.setText ("ONNX Runtime: " + (ort.isLoaded() ? ort.getVersion() : ("not loaded - " + ort.getError())) + "\n" + live.getStatusText(), juce::dontSendNotification);
    matchLabel.setText ("Level match B->A: " + juce::String (proc.getLevelMatchDb(), 1) + " dB", juce::dontSendNotification);

    breathMeter = live.getBreath();
    fallbackMeter = live.getFallback();
    repaint (footerArea);
}
} // namespace revoice

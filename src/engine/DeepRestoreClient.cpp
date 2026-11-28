#include "DeepRestoreClient.h"
#include "../ai/OrtRuntime.h"

namespace revoice
{
static juce::File engineVenvRoot()
{
#if JUCE_WINDOWS
    return juce::File::getSpecialLocation (juce::File::windowsLocalAppData).getChildFile ("REVOICE").getChildFile ("engine-venv");
#else
    return juce::File::getSpecialLocation (juce::File::userHomeDirectory).getChildFile (".local/share/REVOICE/engine-venv");
#endif
}

juce::File DeepRestoreClient::findPython()
{
    const auto env = juce::SystemStats::getEnvironmentVariable ("REVOICE_PYTHON", {});
    if (env.isNotEmpty() && juce::File (env).existsAsFile()) return juce::File (env);
    auto settings = getUserDataFolder().getChildFile ("settings.json");
    if (settings.existsAsFile())
    {
        auto p = juce::JSON::parse (settings).getProperty ("python", "").toString();
        if (p.isNotEmpty() && juce::File (p).existsAsFile()) return juce::File (p);
    }
#if JUCE_WINDOWS
    auto v = engineVenvRoot().getChildFile ("Scripts").getChildFile ("python.exe");
#else
    auto v = engineVenvRoot().getChildFile ("bin").getChildFile ("python");
#endif
    return v.existsAsFile() ? v : juce::File();
}

juce::File DeepRestoreClient::findEngineScript()
{
    const auto bin = getPluginBinaryFolder();
    for (auto d : { bin.getParentDirectory().getChildFile ("Resources").getChildFile ("engine"),
                    bin.getChildFile ("engine"),
                    juce::File (juce::SystemStats::getEnvironmentVariable ("REVOICE_ENGINE_DIR", {})) })
        if (d.getChildFile ("revoice_engine_cli.py").existsAsFile()) return d.getChildFile ("revoice_engine_cli.py");
    return {};
}

bool DeepRestoreClient::isAvailable (juce::String& why)
{
    if (findEngineScript() == juce::File()) { why = "Deep Restore engine scripts not found in the plugin bundle."; return false; }
    if (findPython() == juce::File()) { why = "Deep Restore engine is not installed (run install_engine.ps1)."; return false; }
    return true;
}

static bool writeWav (const juce::File& f, const juce::AudioBuffer<float>& b, double fs)
{
    f.deleteFile();
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> os (f.createOutputStream().release());
    if (os == nullptr) return false;
    std::unique_ptr<juce::AudioFormatWriter> w (wav.createWriterFor (os.get(), fs, (unsigned) b.getNumChannels(), 32, {}, 0));
    if (w == nullptr) return false;
    os.release();
    return w->writeFromAudioSampleBuffer (b, 0, b.getNumSamples());
}

bool DeepRestoreClient::run (const juce::AudioBuffer<float>& in48, juce::AudioBuffer<float>& out48, const Options& opts,
                             std::function<bool (float, const juce::String&)> progress, juce::String& report, juce::String& error)
{
    juce::String why;
    if (! isAvailable (why)) { error = why; return false; }
    const auto py = findPython();
    const auto script = findEngineScript();

    auto jobDir = getCacheFolder().getChildFile ("jobs").getChildFile (juce::Uuid().toString());
    jobDir.createDirectory();
    const auto inFile = jobDir.getChildFile ("input.wav"), outFile = jobDir.getChildFile ("output.wav");
    const auto progFile = jobDir.getChildFile ("progress.json"), repFile = jobDir.getChildFile ("report.json");
    const auto logFile = jobDir.getChildFile ("engine.log");
    if (! writeWav (inFile, in48, 48000.0)) { error = "could not write job input"; return false; }

    auto* job = new juce::DynamicObject();
    job->setProperty ("input", inFile.getFullPathName());
    job->setProperty ("output", outFile.getFullPathName());
    job->setProperty ("progress", progFile.getFullPathName());
    job->setProperty ("report", repFile.getFullPathName());
    job->setProperty ("log", logFile.getFullPathName());
    job->setProperty ("sample_rate", 48000);
    job->setProperty ("super_resolution", opts.superResolution);
    job->setProperty ("generative", opts.generative);
    job->setProperty ("device", opts.device);
    job->setProperty ("strength", opts.strength);
    const auto jobFile = jobDir.getChildFile ("job.json");
    jobFile.replaceWithText (juce::JSON::toString (juce::var (job)));

    juce::ChildProcess proc;
    if (! proc.start (juce::StringArray { py.getFullPathName(), script.getFullPathName(), "--job", jobFile.getFullPathName() }, 0))
    {
        error = "failed to start Python engine: " + py.getFullPathName();
        return false;
    }
    bool cancelled = false;
    while (proc.isRunning())
    {
        juce::Thread::sleep (250);
        float frac = 0.0f; juce::String msg = "Deep Restore running";
        if (progFile.existsAsFile())
        {
            auto pj = juce::JSON::parse (progFile.loadFileAsString());
            frac = (float) (double) pj.getProperty ("fraction", 0.0);
            msg = pj.getProperty ("message", msg).toString();
        }
        if (progress && ! progress (frac, msg)) { cancelled = true; proc.kill(); break; }
    }
    if (cancelled) { error = "cancelled"; return false; }
    const auto code = proc.getExitCode();
    if (repFile.existsAsFile()) report = repFile.loadFileAsString();
    if (code != 0 || ! outFile.existsAsFile())
    {
        error = "Deep Restore engine failed (exit " + juce::String ((int) code) + ")";
        const auto why = repFile.existsAsFile() ? juce::JSON::parse (repFile).getProperty ("error", "").toString() : juce::String();
        if (why.isNotEmpty()) error << ": " << why;
        else if ((juce::uint32) code == 0xC0000005u) error << ": the Python engine crashed (access violation, usually out of memory in PyTorch/CUDA)";
        error << "\nFull log: " << logFile.getFullPathName();
        jobDir.getChildFile ("keep").create();   // keep the job folder for diagnosis
        return false;
    }
    juce::AudioFormatManager fm; fm.registerBasicFormats();
    std::unique_ptr<juce::AudioFormatReader> r (fm.createReaderFor (outFile));
    if (r == nullptr || (int) r->sampleRate != 48000 || (int) r->numChannels != in48.getNumChannels())
    {
        error = "engine output has wrong format";
        return false;
    }
    // The engine guarantees equal length; enforce it anyway (sample alignment is re-verified by the caller).
    out48.setSize (in48.getNumChannels(), in48.getNumSamples());
    out48.clear();
    r->read (&out48, 0, (int) std::min<juce::int64> (r->lengthInSamples, in48.getNumSamples()), 0, true, true);
    jobDir.deleteRecursively();
    return true;
}
} // namespace revoice

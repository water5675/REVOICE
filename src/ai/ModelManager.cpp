#include "ModelManager.h"
#include <juce_cryptography/juce_cryptography.h>

namespace revoice
{
ModelManager& ModelManager::get()
{
    static ModelManager m;
    return m;
}

juce::Array<juce::File> ModelManager::getSearchFolders() const
{
    juce::Array<juce::File> dirs;
    const auto bin = getPluginBinaryFolder();
    // VST3 bundle: REVOICE.vst3/Contents/x86_64-win/REVOICE.vst3  -> Contents/Resources/models
    dirs.add (bin.getParentDirectory().getChildFile ("Resources").getChildFile ("models"));
    dirs.add (bin.getChildFile ("models"));
    dirs.add (getUserDataFolder().getChildFile ("models"));
    const auto env = juce::SystemStats::getEnvironmentVariable ("REVOICE_MODELS_DIR", {});
    if (env.isNotEmpty()) dirs.add (juce::File (env));
    return dirs;
}

void ModelManager::rescan()
{
    std::lock_guard<std::mutex> l (lock);
    entries.clear();
    for (auto& dir : getSearchFolders())
    {
        auto mf = dir.getChildFile ("manifest.json");
        if (! mf.existsAsFile()) continue;
        auto json = juce::JSON::parse (mf);
        auto* arr = json.getProperty ("models", juce::var()).getArray();
        if (arr == nullptr) continue;
        for (auto& m : *arr)
        {
            ModelEntry e;
            e.raw = m;
            e.folder = dir;
            e.id = m.getProperty ("id", "").toString();
            e.kind = m.getProperty ("kind", "").toString();
            e.file = dir.getChildFile (m.getProperty ("file", "").toString());
            e.sha256 = m.getProperty ("sha256", "").toString().toLowerCase();
            e.sampleRate = (int) m.getProperty ("sample_rate", 48000);
            e.hop = (int) m.getProperty ("hop", 0);
            e.fftSize = (int) m.getProperty ("fft_size", 0);
            e.latency = (int) m.getProperty ("latency_samples", 0);
            e.validated = (bool) m.getProperty ("validated", false);
            e.license = m.getProperty ("license", "").toString();
            e.source = m.getProperty ("source", "").toString();
            if (e.kind.isNotEmpty() && e.file.existsAsFile()) entries.push_back (e);
        }
    }
    auto hc = getCacheFolder().getChildFile ("hashes.json");
    hashCache = hc.existsAsFile() ? juce::JSON::parse (hc) : juce::var (new juce::DynamicObject());
    if (! hashCache.isObject()) hashCache = juce::var (new juce::DynamicObject());
    scanned = true;
}

ModelEntry ModelManager::find (const juce::String& kind)
{
    {
        std::lock_guard<std::mutex> l (lock);
        if (scanned)
        {
            ModelEntry best;
            // Test hook for CI smoke tests only: REVOICE_ALLOW_UNVALIDATED=1
            static const bool allowUnvalidated = juce::SystemStats::getEnvironmentVariable ("REVOICE_ALLOW_UNVALIDATED", {}) == "1";
            for (auto& e : entries)       // later folders (user) override earlier (bundle)
                if (e.kind == kind && (e.validated || allowUnvalidated) && e.sampleRate == 48000) best = e;
            return best;
        }
    }
    rescan();
    return find (kind);
}

bool ModelManager::verify (const ModelEntry& e, juce::String& err)
{
    if (e.sha256.isEmpty()) { err = "manifest has no sha256 for " + e.id; return false; }
    const auto key = e.file.getFullPathName();
    const auto size = e.file.getSize();
    const auto mtime = e.file.getLastModificationTime().toMilliseconds();
    {
        std::lock_guard<std::mutex> l (lock);
        auto c = hashCache.getProperty (key, juce::var());
        if (c.isObject() && (juce::int64) c.getProperty ("size", 0) == size
            && (juce::int64) c.getProperty ("mtime", 0) == mtime)
        {
            const bool ok = c.getProperty ("sha256", "").toString() == e.sha256;
            if (! ok) err = "checksum mismatch for " + e.file.getFileName();
            return ok;
        }
    }
    juce::FileInputStream in (e.file);
    if (! in.openedOk()) { err = "cannot read " + e.file.getFullPathName(); return false; }
    const auto digest = juce::SHA256 (in).toHexString().toLowerCase();
    {
        std::lock_guard<std::mutex> l (lock);
        auto* obj = new juce::DynamicObject();
        obj->setProperty ("size", size); obj->setProperty ("mtime", mtime); obj->setProperty ("sha256", digest);
        if (auto* root = hashCache.getDynamicObject()) root->setProperty (key, juce::var (obj));
        getCacheFolder().getChildFile ("hashes.json").replaceWithText (juce::JSON::toString (hashCache));
    }
    if (digest != e.sha256) { err = "checksum mismatch for " + e.file.getFileName(); return false; }
    return true;
}

juce::String ModelManager::describe()
{
    std::lock_guard<std::mutex> l (lock);
    juce::String s;
    for (auto& e : entries)
        s << e.kind << ": " << e.id << (e.validated ? "" : " (NOT validated - ignored)") << "  [" << e.license << "]\n";
    if (s.isEmpty()) s = "No models found.";
    return s;
}

#if REVOICE_HAS_ORT
ModelManager::Loaded ModelManager::getSession (const ModelEntry& e, bool preferGpu, juce::String& err)
{
    Loaded out;
    if (! verify (e, err)) return out;
    const auto key = e.file.getFullPathName() + (preferGpu ? "|gpu" : "|cpu");
    {
        std::lock_guard<std::mutex> l (lock);
        auto it = sessions.find (key);
        if (it != sessions.end())
            if (auto s = it->second.lock()) { out.session = s; out.provider = providers[key]; return out; }
    }
    const auto cacheFile = getCacheFolder().getChildFile (e.sha256.substring (0, 16) + "_cpu_opt.onnx");
    // Live streaming models are tiny per-frame graphs: 1 intra-op thread is fastest and most predictable.
    auto r = OrtRuntime::get().createSession (e.file, preferGpu, 1, cacheFile, err);
    if (r.session == nullptr) return out;
    std::lock_guard<std::mutex> l (lock);
    sessions[key] = r.session;
    providers[key] = r.provider;
    out.session = r.session; out.provider = r.provider; out.note = r.note;
    return out;
}
#endif
} // namespace revoice

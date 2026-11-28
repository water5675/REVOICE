#pragma once
#include "OrtRuntime.h"
#include <map>

namespace revoice
{
/** One entry of a models/manifest.json file. */
struct ModelEntry
{
    juce::String id, kind, license, source;
    juce::File file, folder;
    juce::String sha256;
    int sampleRate = 48000, hop = 0, fftSize = 0, latency = 0;
    bool validated = false;
    juce::var raw;      // full JSON object for kind-specific fields
    bool isValid() const { return file.existsAsFile(); }
};

/**
    Locates, verifies (SHA-256, cached by size+mtime) and loads models.  Sessions are shared by all
    plugin instances in the process.  Search order (later overrides earlier):
        <bundle>/Contents/Resources/models, <plugin folder>/models,
        %APPDATA%/REVOICE/models (user / custom-trained models), $REVOICE_MODELS_DIR
*/
class ModelManager
{
public:
    static ModelManager& get();

    void rescan();
    /** Best model of the given kind ("dfn3_stream", "revoice_spectral"), or invalid entry. */
    ModelEntry find (const juce::String& kind);
    juce::Array<juce::File> getSearchFolders() const;
    juce::String describe();

    /** Verifies the checksum (cached). */
    bool verify (const ModelEntry& e, juce::String& err);

#if REVOICE_HAS_ORT
    struct Loaded { std::shared_ptr<Ort::Session> session; juce::String provider, note; };
    /** Loads (or returns cached) session; safe to call from worker threads, never the audio thread. */
    Loaded getSession (const ModelEntry& e, bool preferGpu, juce::String& err);
#endif

private:
    ModelManager() = default;
    std::mutex lock;
    bool scanned = false;
    std::vector<ModelEntry> entries;
    juce::var hashCache;
#if REVOICE_HAS_ORT
    std::map<juce::String, std::weak_ptr<Ort::Session>> sessions;
    std::map<juce::String, juce::String> providers;
#endif
};
} // namespace revoice

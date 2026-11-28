#pragma once
#include <juce_core/juce_core.h>
#include <memory>
#include <mutex>

#if REVOICE_HAS_ORT
 #ifndef ORT_API_MANUAL_INIT
  #define ORT_API_MANUAL_INIT
 #endif
 #include <onnxruntime_cxx_api.h>
#endif

namespace revoice
{
/**
    Loads ONNX Runtime at runtime from the plugin's own folder (never via the import table), so:
      - the plugin still loads (DSP-only) when the runtime is missing,
      - an unrelated onnxruntime.dll in System32 / the host folder is never picked up.
    GPU (CUDA execution provider) is attempted only when requested and silently falls back to CPU.
*/
class OrtRuntime
{
public:
    static OrtRuntime& get();

    bool ensureLoaded();                         // idempotent, thread-safe
    bool isLoaded() const noexcept { return loaded; }
    juce::String getVersion() const { return version; }
    juce::String getError() const { std::lock_guard<std::mutex> l (lock); return error; }
    juce::File getLibraryFile() const { return libFile; }

    /** Extra folder containing CUDA/cuDNN DLLs (e.g. the Deep Restore venv's torch/lib). */
    void addGpuLibraryFolder (const juce::File& dir);

#if REVOICE_HAS_ORT
    Ort::Env& env();
    struct SessionResult
    {
        std::shared_ptr<Ort::Session> session;
        juce::String provider;   // "CUDA" or "CPU"
        juce::String note;       // why GPU was not used, etc.
    };
    /** Creates a session; tries CUDA first if preferGpu, falls back to CPU. Throws nothing. */
    SessionResult createSession (const juce::File& model, bool preferGpu, int intraThreads,
                                 const juce::File& optimizedCacheFile, juce::String& errorOut);
#endif

private:
    OrtRuntime() = default;
    mutable std::mutex lock;
    bool loaded = false, attempted = false;
    juce::String version, error;
    juce::File libFile;
    void* handle = nullptr;
#if REVOICE_HAS_ORT
    Ort::Env* envPtr = nullptr;  // intentionally leaked: avoids teardown-order problems on plugin unload
#endif
};

juce::File getPluginBinaryFolder();
juce::File getUserDataFolder();     // %APPDATA%/REVOICE (models, presets, settings)
juce::File getCacheFolder();        // %LOCALAPPDATA%/REVOICE/cache
} // namespace revoice

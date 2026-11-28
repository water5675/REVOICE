#include "OrtRuntime.h"

#if JUCE_WINDOWS
 #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
 #endif
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
#else
 #include <dlfcn.h>
#endif

namespace revoice
{
juce::File getPluginBinaryFolder()
{
    // For a plugin DLL, JUCE resolves currentExecutableFile to the module containing this code.
    return juce::File::getSpecialLocation (juce::File::currentExecutableFile).getParentDirectory();
}

juce::File getUserDataFolder()
{
    auto d = juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory).getChildFile ("REVOICE");
    d.createDirectory();
    return d;
}

juce::File getCacheFolder()
{
#if JUCE_WINDOWS
    auto d = juce::File::getSpecialLocation (juce::File::windowsLocalAppData).getChildFile ("REVOICE").getChildFile ("cache");
#else
    auto d = juce::File::getSpecialLocation (juce::File::userHomeDirectory).getChildFile (".cache").getChildFile ("REVOICE");
#endif
    d.createDirectory();
    return d;
}

OrtRuntime& OrtRuntime::get()
{
    static OrtRuntime instance;
    return instance;
}

void OrtRuntime::addGpuLibraryFolder (const juce::File& dir)
{
    if (! dir.isDirectory()) return;
#if JUCE_WINDOWS
    // ORT loads onnxruntime_providers_cuda.dll with the standard search order, which includes PATH;
    // its CUDA/cuDNN dependencies are then resolved from PATH as well.
    const auto path = dir.getFullPathName();
    wchar_t buf[32767];
    const DWORD len = GetEnvironmentVariableW (L"PATH", buf, 32767);
    juce::String current = len > 0 ? juce::String (buf) : juce::String();
    if (! current.containsIgnoreCase (path))
        SetEnvironmentVariableW (L"PATH", (path + ";" + current).toWideCharPointer());
#else
    juce::ignoreUnused (dir);
#endif
}

bool OrtRuntime::ensureLoaded()
{
    std::lock_guard<std::mutex> l (lock);
    if (attempted) return loaded;
    attempted = true;
#if ! REVOICE_HAS_ORT
    error = "This build was compiled without ONNX Runtime support.";
    return false;
#else
    juce::Array<juce::File> candidates;
    const auto envPath = juce::SystemStats::getEnvironmentVariable ("REVOICE_ORT_LIB", {});
    if (envPath.isNotEmpty()) candidates.add (juce::File (envPath));
   #if JUCE_WINDOWS
    candidates.add (getPluginBinaryFolder().getChildFile ("onnxruntime.dll"));
   #elif JUCE_MAC
    candidates.add (getPluginBinaryFolder().getChildFile ("libonnxruntime.dylib"));
   #else
    candidates.add (getPluginBinaryFolder().getChildFile ("libonnxruntime.so"));
    candidates.add (getPluginBinaryFolder().getChildFile ("lib").getChildFile ("libonnxruntime.so"));
   #endif

    using GetApiBaseFn = const OrtApiBase* (ORT_API_CALL*) ();
    GetApiBaseFn getBase = nullptr;
    for (auto& f : candidates)
    {
        if (! f.existsAsFile()) continue;
       #if JUCE_WINDOWS
        HMODULE h = LoadLibraryExW (f.getFullPathName().toWideCharPointer(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (h == nullptr) { error = "LoadLibrary failed for " + f.getFullPathName() + " (error " + juce::String ((int) GetLastError()) + ")"; continue; }
        getBase = reinterpret_cast<GetApiBaseFn> (reinterpret_cast<void*> (GetProcAddress (h, "OrtGetApiBase")));
        handle = (void*) h;
       #else
        void* h = dlopen (f.getFullPathName().toRawUTF8(), RTLD_NOW | RTLD_LOCAL);
        if (h == nullptr) { error = juce::String ("dlopen failed: ") + dlerror(); continue; }
        getBase = reinterpret_cast<GetApiBaseFn> (dlsym (h, "OrtGetApiBase"));
        handle = h;
       #endif
        if (getBase != nullptr) { libFile = f; break; }
    }
    if (getBase == nullptr)
    {
        if (error.isEmpty()) error = "ONNX Runtime library not found next to the plugin binary.";
        return false;
    }
    const OrtApiBase* base = getBase();
    const OrtApi* api = base != nullptr ? base->GetApi (ORT_API_VERSION) : nullptr;
    if (api == nullptr)
    {
        error = "ONNX Runtime library is too old for API version " + juce::String (ORT_API_VERSION);
        return false;
    }
    Ort::InitApi (api);
    version = juce::String (base->GetVersionString());
    try
    {
        envPtr = new Ort::Env (ORT_LOGGING_LEVEL_WARNING, "revoice");
    }
    catch (const std::exception& e)
    {
        error = juce::String ("Failed to create ONNX Runtime environment: ") + e.what();
        return false;
    }
    loaded = true;
    error.clear();
    return true;
#endif
}

#if REVOICE_HAS_ORT
Ort::Env& OrtRuntime::env() { return *envPtr; }

static std::shared_ptr<Ort::Session> makeSession (Ort::Env& env, const juce::File& f, Ort::SessionOptions& so)
{
   #if JUCE_WINDOWS
    return std::make_shared<Ort::Session> (env, f.getFullPathName().toWideCharPointer(), so);
   #else
    return std::make_shared<Ort::Session> (env, f.getFullPathName().toRawUTF8(), so);
   #endif
}

OrtRuntime::SessionResult OrtRuntime::createSession (const juce::File& model, bool preferGpu, int intraThreads,
                                                     const juce::File& cacheFile, juce::String& errorOut)
{
    SessionResult r;
    if (! ensureLoaded()) { errorOut = getError(); return r; }

    auto baseOptions = [&] (bool optimise)
    {
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads (std::max (1, intraThreads));
        so.SetInterOpNumThreads (1);
        so.SetExecutionMode (ExecutionMode::ORT_SEQUENTIAL);
        so.SetGraphOptimizationLevel (optimise ? GraphOptimizationLevel::ORT_ENABLE_ALL : GraphOptimizationLevel::ORT_DISABLE_ALL);
        return so;
    };

    if (preferGpu)
    {
        try
        {
            auto so = baseOptions (true);
            OrtCUDAProviderOptions cuda {};
            cuda.device_id = 0;
            so.AppendExecutionProvider_CUDA (cuda);
            r.session = makeSession (env(), model, so);
            r.provider = "CUDA";
            return r;
        }
        catch (const std::exception& e)
        {
            r.note = juce::String ("CUDA unavailable, using CPU: ") + e.what();
        }
    }

    // CPU: reuse a previously optimised graph if it is newer than the model
    try
    {
        if (cacheFile != juce::File() && cacheFile.existsAsFile()
            && cacheFile.getLastModificationTime() >= model.getLastModificationTime())
        {
            auto so = baseOptions (false);
            r.session = makeSession (env(), cacheFile, so);
            r.provider = "CPU";
            r.note = r.note.isNotEmpty() ? r.note : "loaded optimised model from cache";
            return r;
        }
    }
    catch (const std::exception&)
    {
        cacheFile.deleteFile();
    }

    try
    {
        auto so = baseOptions (true);
        if (cacheFile != juce::File())
        {
            cacheFile.getParentDirectory().createDirectory();
           #if JUCE_WINDOWS
            so.SetOptimizedModelFilePath (cacheFile.getFullPathName().toWideCharPointer());
           #else
            so.SetOptimizedModelFilePath (cacheFile.getFullPathName().toRawUTF8());
           #endif
        }
        r.session = makeSession (env(), model, so);
        r.provider = "CPU";
    }
    catch (const std::exception& e)
    {
        errorOut = juce::String ("Failed to load model ") + model.getFileName() + ": " + e.what();
        r.session.reset();
    }
    return r;
}
#endif
} // namespace revoice

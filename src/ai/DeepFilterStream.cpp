#include "DeepFilterStream.h"

namespace revoice
{
#if REVOICE_HAS_ORT
struct StatefulOnnxStream::Impl
{
    std::shared_ptr<Ort::Session> session;
    Ort::MemoryInfo mem { Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault) };
    struct Tensor
    {
        std::string name; std::vector<int64_t> shape; std::vector<float> data[2];
        std::vector<Ort::Value> values;   // [parity]
        std::vector<float> init;
    };
    std::vector<Tensor> states;           // state inputs, paired with "<prefix><name>" outputs
    std::vector<std::string> stateOutNames;
    std::vector<Tensor> constants;        // non-state inputs other than audio
    std::vector<Tensor> extras;           // outputs we do not use (bound to scratch)
    std::string audioIn, audioOut;
    std::vector<int64_t> audioInShape, audioOutShape;
    std::vector<float> inBuf, outBuf;
    std::unique_ptr<Ort::Value> inVal, outVal;
    std::unique_ptr<Ort::IoBinding> binding[2];
    int parity = 0;
};
#else
struct StatefulOnnxStream::Impl {};
#endif

StatefulOnnxStream::StatefulOnnxStream() = default;
StatefulOnnxStream::~StatefulOnnxStream() = default;

#if REVOICE_HAS_ORT
static size_t numel (const std::vector<int64_t>& s) { size_t n = 1; for (auto d : s) n *= (size_t) std::max<int64_t> (1, d); return n; }
#endif

bool StatefulOnnxStream::init (const ModelEntry& e, bool preferGpu, juce::String& err)
{
    ready = false;
#if ! REVOICE_HAS_ORT
    juce::ignoreUnused (e, preferGpu);
    err = "ONNX Runtime support not compiled in";
    return false;
#else
    auto loaded = ModelManager::get().getSession (e, preferGpu, err);
    if (loaded.session == nullptr) return false;
    provider = loaded.provider;
    try
    {
        auto im = std::make_unique<Impl>();
        im->session = loaded.session;
        Ort::Session& s = *im->session;
        Ort::AllocatorWithDefaultOptions alloc;
        im->audioIn  = e.raw.getProperty ("audio_input", "input_frame").toString().toStdString();
        im->audioOut = e.raw.getProperty ("audio_output", "enhanced_audio_frame").toString().toStdString();
        const std::string prefix = e.raw.getProperty ("state_output_prefix", "new_").toString().toStdString();
        const auto stateInit = e.raw.getProperty ("state_init", juce::var());
        const auto constInit = e.raw.getProperty ("constant_inputs", juce::var());

        std::vector<std::string> outNames;
        std::vector<std::vector<int64_t>> outShapes;
        for (size_t i = 0; i < s.GetOutputCount(); ++i)
        {
            outNames.push_back (s.GetOutputNameAllocated (i, alloc).get());
            Ort::TypeInfo ti = s.GetOutputTypeInfo (i);
            outShapes.push_back (ti.GetTensorTypeAndShapeInfo().GetShape());
        }
        auto findOut = [&] (const std::string& n) { for (size_t i = 0; i < outNames.size(); ++i) if (outNames[i] == n) return (int) i; return -1; };

        for (size_t i = 0; i < s.GetInputCount(); ++i)
        {
            const std::string name = s.GetInputNameAllocated (i, alloc).get();
            Ort::TypeInfo typeInfo = s.GetInputTypeInfo (i);          // must outlive the tensor info view
            auto info = typeInfo.GetTensorTypeAndShapeInfo();
            if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) { err = "input " + juce::String (name) + " is not float32"; return false; }
            auto shape = info.GetShape();
            for (auto& d : shape) if (d < 0) d = 1;
            if (name == im->audioIn) { im->audioInShape = shape; continue; }
            Impl::Tensor t; t.name = name; t.shape = shape;
            const size_t n = numel (shape);
            t.init.assign (n, 0.0f);
            auto si = stateInit.getProperty (juce::Identifier (juce::String (name)), juce::var());
            if (si.isObject())
            {
                if (auto* ls = si.getProperty ("linspace", juce::var()).getArray(); ls != nullptr && ls->size() == 2)
                {
                    const float a = (float) (double) (*ls)[0], b = (float) (double) (*ls)[1];
                    for (size_t k = 0; k < n; ++k) t.init[k] = n > 1 ? a + (b - a) * (float) k / (float) (n - 1) : a;
                }
                else if (si.hasProperty ("fill"))
                    std::fill (t.init.begin(), t.init.end(), (float) (double) si.getProperty ("fill", 0.0));
            }
            const auto pairs = e.raw.getProperty ("state_pairs", juce::var());
            const std::string outName = pairs.isObject() && pairs.hasProperty (juce::Identifier (juce::String (name)))
                                          ? pairs.getProperty (juce::Identifier (juce::String (name)), "").toString().toStdString()
                                          : prefix + name;
            const int oi = findOut (outName);
            if (oi >= 0) { im->states.push_back (std::move (t)); im->stateOutNames.push_back (outName); }
            else
            {
                if (constInit.hasProperty (juce::Identifier (juce::String (name))))
                    std::fill (t.init.begin(), t.init.end(), (float) (double) constInit.getProperty (juce::Identifier (juce::String (name)), 0.0));
                im->constants.push_back (std::move (t));
            }
        }
        const int ao = findOut (im->audioOut);
        if (im->audioInShape.empty() || ao < 0) { err = "model lacks audio input/output named in manifest"; return false; }
        im->audioOutShape = outShapes[(size_t) ao];
        for (auto& d : im->audioOutShape) if (d < 0) d = 1;
        hop = (int) numel (im->audioInShape);
        if ((int) numel (im->audioOutShape) != hop) { err = "audio in/out sizes differ"; return false; }

        im->inBuf.assign ((size_t) hop, 0.0f); im->outBuf.assign ((size_t) hop, 0.0f);
        im->inVal  = std::make_unique<Ort::Value> (Ort::Value::CreateTensor<float> (im->mem, im->inBuf.data(), im->inBuf.size(), im->audioInShape.data(), im->audioInShape.size()));
        im->outVal = std::make_unique<Ort::Value> (Ort::Value::CreateTensor<float> (im->mem, im->outBuf.data(), im->outBuf.size(), im->audioOutShape.data(), im->audioOutShape.size()));

        for (auto& t : im->states)
        {
            for (int p = 0; p < 2; ++p)
            {
                t.data[p] = t.init;
                t.values.push_back (Ort::Value::CreateTensor<float> (im->mem, t.data[p].data(), t.data[p].size(), t.shape.data(), t.shape.size()));
            }
        }
        for (auto& t : im->constants)
        {
            t.data[0] = t.init;
            t.values.push_back (Ort::Value::CreateTensor<float> (im->mem, t.data[0].data(), t.data[0].size(), t.shape.data(), t.shape.size()));
        }
        // unused outputs (e.g. lsnr) -> scratch buffers when static, else let ORT allocate
        for (size_t i = 0; i < outNames.size(); ++i)
        {
            const auto& n = outNames[i];
            if (n == im->audioOut) continue;
            if (std::find (im->stateOutNames.begin(), im->stateOutNames.end(), n) != im->stateOutNames.end()) continue;
            Impl::Tensor t; t.name = n; t.shape = outShapes[i];
            bool dynamic = false; for (auto d : t.shape) if (d < 0) dynamic = true;
            if (! dynamic)
            {
                t.data[0].assign (numel (t.shape), 0.0f);
                t.values.push_back (Ort::Value::CreateTensor<float> (im->mem, t.data[0].data(), t.data[0].size(), t.shape.data(), t.shape.size()));
            }
            im->extras.push_back (std::move (t));
        }

        for (int p = 0; p < 2; ++p)
        {
            im->binding[p] = std::make_unique<Ort::IoBinding> (s);
            auto& b = *im->binding[p];
            b.BindInput (im->audioIn.c_str(), *im->inVal);
            b.BindOutput (im->audioOut.c_str(), *im->outVal);
            for (size_t k = 0; k < im->states.size(); ++k)
            {
                b.BindInput (im->states[k].name.c_str(), im->states[k].values[(size_t) p]);
                b.BindOutput (im->stateOutNames[k].c_str(), im->states[k].values[(size_t) (1 - p)]);
            }
            for (auto& c : im->constants) b.BindInput (c.name.c_str(), c.values[0]);
            for (auto& x : im->extras)
                if (! x.values.empty()) b.BindOutput (x.name.c_str(), x.values[0]);
                else b.BindOutput (x.name.c_str(), im->mem);
        }
        impl = std::move (im);
        ready = true;
        // warm-up run (first Run() allocates arenas / kernels)
        std::vector<float> z ((size_t) hop, 0.0f), o ((size_t) hop, 0.0f);
        for (int i = 0; i < 3; ++i) processHop (z.data(), o.data());
        resetState();
        return ready;
    }
    catch (const std::exception& ex)
    {
        err = juce::String ("model init failed: ") + ex.what();
        impl.reset();
        return false;
    }
#endif
}

void StatefulOnnxStream::resetState() noexcept
{
#if REVOICE_HAS_ORT
    if (impl == nullptr) return;
    for (auto& t : impl->states) { t.data[0] = t.init; std::copy (t.init.begin(), t.init.end(), t.data[1].begin()); }
    impl->parity = 0;
#endif
}

bool StatefulOnnxStream::processHop (const float* in, float* out) noexcept
{
#if REVOICE_HAS_ORT
    if (! ready || impl == nullptr) return false;
    try
    {
        std::copy (in, in + hop, impl->inBuf.begin());
        impl->session->Run (Ort::RunOptions { nullptr }, *impl->binding[impl->parity]);
        impl->parity ^= 1;
        std::copy (impl->outBuf.begin(), impl->outBuf.end(), out);
        return true;
    }
    catch (...)
    {
        return false;
    }
#else
    juce::ignoreUnused (in, out);
    return false;
#endif
}

// ---------------------------------------------------------------- DeepFilterStream
bool DeepFilterStream::peekConfig (int& hopOut, int& latencyOut)
{
    auto e = ModelManager::get().find ("dfn3_stream");
    if (! e.isValid() || e.hop <= 0) return false;
    hopOut = e.hop; latencyOut = e.latency;
    return true;
}

bool DeepFilterStream::init (bool preferGpu, juce::String& status)
{
    auto e = ModelManager::get().find ("dfn3_stream");
    if (! e.isValid()) { status = "DeepFilterNet3 model not installed"; return false; }
    hop = e.hop; latency = e.latency;
    juce::String err;
    if (! stream.init (e, preferGpu, err)) { status = err; return false; }
    if (stream.getHop() != hop) { status = "manifest hop does not match model"; return false; }
    status = "DeepFilterNet3 (" + stream.getProvider() + ")";
    return true;
}
} // namespace revoice

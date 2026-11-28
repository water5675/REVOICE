#include "RevoiceModel.h"

namespace revoice
{
bool RevoiceModel::peekConfig (int& fftSize, int& hopOut)
{
    auto e = ModelManager::get().find ("revoice_spectral");
    if (! e.isValid() || e.fftSize <= 0 || e.hop <= 0) return false;
    fftSize = e.fftSize; hopOut = e.hop;
    return true;
}

bool RevoiceModel::init (bool preferGpu, juce::String& status)
{
    ready = false;
    auto e = ModelManager::get().find ("revoice_spectral");
    if (! e.isValid()) { status = "No validated REVOICE reconstruction model installed"; return false; }
    if (! juce::isPowerOfTwo (e.fftSize) || e.hop <= 0) { status = "invalid REVOICE model manifest"; return false; }
    hop = e.hop; bins = e.fftSize / 2 + 1;
    juce::String err;
    if (! stream.init (e, preferGpu, err)) { status = err; return false; }
    if (stream.getHop() != 2 * bins) { status = "REVOICE model spectrum size does not match manifest"; return false; }
    int order = 0; while ((1 << order) < e.fftSize) ++order;
    ana.prepare (order, hop); syn.prepare (order, hop);
    spec.assign ((size_t) bins, {}); packedIn.assign ((size_t) (2 * bins), 0.0f); packedOut.assign ((size_t) (2 * bins), 0.0f);
    ready = true;
    status = "REVOICE model " + e.id + " (" + stream.getProvider() + ")";
    return true;
}

void RevoiceModel::reset() noexcept { ana.reset(); syn.reset(); stream.resetState(); }

bool RevoiceModel::process (const float* in, float* out, int n) noexcept
{
    if (! ready) { std::fill (out, out + n, 0.0f); return false; }
    bool ok = true;
    for (int off = 0; off + hop <= n; off += hop)
    {
        ana.analyse (in + off, spec.data());
        for (int k = 0; k < bins; ++k) { packedIn[(size_t) k] = spec[(size_t) k].real(); packedIn[(size_t) (bins + k)] = spec[(size_t) k].imag(); }
        if (! stream.processHop (packedIn.data(), packedOut.data()) || ! allFinite (packedOut.data(), 2 * bins))
        {
            ok = false;
            std::fill (packedOut.begin(), packedOut.end(), 0.0f);
        }
        for (int k = 0; k < bins; ++k) spec[(size_t) k] = cfloat (packedOut[(size_t) k], packedOut[(size_t) (bins + k)]);
        syn.synthesise (spec.data(), out + off);
    }
    return ok;
}
} // namespace revoice

# Licences of models and dependencies

Verified November 2026 against each project's repository / model card. Everything runs locally; no paid APIs.

| Component | Used for | Licence | Ships in the plugin? | Source |
|---|---|---|---|---|
| JUCE 8.0.15 | plugin framework | **AGPLv3 or JUCE licence** (free *Starter* tier up to US$20k revenue/funding in the last 12 months, no splash screen) | linked | github.com/juce-framework/JUCE |
| VST 3 SDK 3.8.0 (bundled with JUCE 8.0.15) | VST3 format | MIT (since 3.8.0) | linked | steinbergmedia.github.io/vst3_dev_portal |
| ONNX Runtime (newest stable on NuGet at build time) | neural inference (CPU / CUDA EP) | MIT | DLLs bundled | NuGet `Microsoft.ML.OnnxRuntime` / `.Gpu.Windows` (the GitHub repo has returned 404 since Nov 2026) |
| DeepFilterNet3 weights + code | Noise Removal (Live/Studio/Deep) | MIT OR Apache-2.0 | ONNX model bundled | github.com/Rikorose/DeepFilterNet |
| torchDF streaming export (grazder/DeepFilterNet) | the streaming ONNX graph that is shipped | MIT OR Apache-2.0 (same repository licence) | ONNX model bundled | github.com/grazder/DeepFilterNet |
| ClearerVoice-Studio code | Deep Restore engine | Apache-2.0 | installed by `install_engine.ps1` | github.com/modelscope/ClearerVoice-Studio |
| MossFormer2_SE_48K weights | Deep Restore enhancement | Apache-2.0 (model card) | downloaded & cached on first use | huggingface.co/alibabasglab/MossFormer2_SE_48K |
| MossFormer2_SR_48K weights | Deep Restore super-resolution | Apache-2.0 (model card) | downloaded & cached on first use | huggingface.co/alibabasglab/MossFormer2_SR_48K |
| Resemble-Enhance code + weights | optional generative stage | MIT | optional install (`-Generative`) | github.com/resemble-ai/resemble-enhance |
| SpeechBrain ECAPA (spkrec-ecapa-voxceleb) | optional identity checks / loss | Apache-2.0 | optional | huggingface.co/speechbrain/spkrec-ecapa-voxceleb |
| PyTorch / torchaudio | Deep Restore engine, training | BSD-3-Clause / BSD-2-Clause | engine venv only | pytorch.org |
| NVIDIA CUDA / cuDNN runtime | GPU acceleration | NVIDIA EULA (redistributable components) | **not** bundled: taken from the NVIDIA driver/toolkit or the PyTorch wheels in the engine venv | nvidia.com |

## What this means for you

* **JUCE**: if you distribute the built plugin you must either release REVOICE's source under the
  AGPLv3, or hold a JUCE licence (Starter is free below the revenue limit). This repository does
  not choose for you - add a LICENSE file that matches your choice.
* The bundled models and ONNX Runtime are permissive (MIT/Apache-2.0); their licence texts are
  copied into `REVOICE.vst3/Contents/Resources/models/licenses/` by CI.
* **Your own trained REVOICE model** inherits the terms of the vocal data you train it on. Many
  singing datasets are research-only / non-commercial; check before distributing a model.
* Test audio used by CI (DeepFilterNet repository assets: freesound clips and a simulated RIR) is
  fetched at test time and is not redistributed in the plugin package.
* VoiceFixer is mentioned in the generative evaluation script as a candidate; verify its licence
  before relying on it - it is not installed by default.

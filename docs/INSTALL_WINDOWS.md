# Installing REVOICE on Windows 11 (FL Studio)

Easiest: run **REVOICE-Setup-CPU.exe** (or **REVOICE-Setup-CUDA.exe** for NVIDIA GPUs) from the
GitHub Releases page; it installs `REVOICE.vst3` into your VST3 folder. Then do step 3.

Manual alternative:
1. Download **REVOICE-Windows-CPU.zip** or **REVOICE-Windows-CUDA.zip**.
2. Extract and copy the whole **`REVOICE.vst3`** folder (that folder *is* the VST3 plugin) to
   `C:\Program Files\Common Files\VST3\`
   (keep the folder intact: it contains the plugin, ONNX Runtime and the models).
3. FL Studio: *Options > Manage plugins > Find installed plugins*, then load REVOICE on the mixer
   insert that receives your vocal. FL Studio compensates the reported latency automatically.

## Using an existing recording
Drag the vocal file onto REVOICE (or *Load file...*), set the controls, press **Reconstruct**,
**Preview** to compare A/B, then drag **"Drag result into FL"** onto the playlist or **Export WAV**.
No re-recording needed. Mono files are used on both channels; stereo files are mixed to mono on a
mono insert.

## GPU (optional)
* Use the CUDA package and an NVIDIA GPU with a current driver.
* ONNX Runtime's CUDA provider needs the CUDA 12 runtime and cuDNN 9 DLLs. Either install them
  from NVIDIA, or install the Deep Restore engine (below): REVOICE adds the engine's
  `torch\lib` folder (which contains those DLLs) to its search path automatically.
* Tick **Use GPU (CUDA)**. If CUDA cannot be initialised, REVOICE falls back to CPU and says so in
  the status line. Streaming Live models are usually faster on CPU anyway.

## Deep Restore engine (optional, for ClearerVoice-Studio + GPU reconstruction)
Requires Python 3.10-3.12 (python.org installer, "Add to PATH").
```
powershell -ExecutionPolicy Bypass -File "C:\Program Files\Common Files\VST3\REVOICE.vst3\Contents\Resources\engine\install_engine.ps1"
```
Add `-Cpu` for machines without NVIDIA GPUs and `-Generative` for the optional generative stage.
The script creates `%LOCALAPPDATA%\REVOICE\engine-venv` and pre-downloads the MossFormer2 models
into `%LOCALAPPDATA%\REVOICE\engine-cache`. To use another interpreter, put
`{"python": "C:\\path\\to\\python.exe"}` in `%APPDATA%\REVOICE\settings.json`.

## Custom models
Exported REVOICE models (training/) go to `%APPDATA%\REVOICE\models\` together with their
`manifest.json`. Only models whose manifest says `"validated": true` are loaded.

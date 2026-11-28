# Installs the REVOICE Deep Restore engine into %LOCALAPPDATA%\REVOICE\engine-venv
# Usage (PowerShell):  powershell -ExecutionPolicy Bypass -File install_engine.ps1 [-Cpu] [-Generative]
param([switch]$Cpu, [switch]$Generative)
$ErrorActionPreference = "Stop"

$root = Join-Path $env:LOCALAPPDATA "REVOICE"
$venv = Join-Path $root "engine-venv"
New-Item -ItemType Directory -Force -Path $root | Out-Null

$py = (Get-Command py -ErrorAction SilentlyContinue)
if ($py) { & py -3.11 -m venv $venv } else { & python -m venv $venv }
$pip = Join-Path $venv "Scripts\python.exe"

& $pip -m pip install --upgrade pip wheel
if ($Cpu) {
    & $pip -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
} else {
    # CUDA 12.8 build: supports RTX 50-series (Blackwell) as well as older GPUs (driver >= 570).
    # Also provides cuDNN 9 DLLs that the plugin's ONNX Runtime CUDA provider can reuse.
    & $pip -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
}
& $pip -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
if ($Generative) { & $pip -m pip install resemble-enhance speechbrain }

# Pre-download / cache the ClearerVoice checkpoints so the first Deep Restore is fast
$cache = Join-Path $root "engine-cache"
New-Item -ItemType Directory -Force -Path $cache | Out-Null
Push-Location $cache
& $pip -c "from clearvoice import ClearVoice; ClearVoice(task='speech_enhancement', model_names=['MossFormer2_SE_48K']); ClearVoice(task='speech_super_resolution', model_names=['MossFormer2_SR_48K']); print('models cached')"
Pop-Location

& $pip -c "import torch; print('CUDA available:', torch.cuda.is_available())"
Write-Host "REVOICE Deep Restore engine installed at $venv"

#!/usr/bin/env bash
# Linux/macOS equivalent of install_engine.ps1 (venv in ~/.local/share/REVOICE/engine-venv)
set -euo pipefail
ROOT="$HOME/.local/share/REVOICE"; VENV="$ROOT/engine-venv"
mkdir -p "$ROOT"
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip wheel
if [[ "${1:-}" == "--cpu" ]]; then
  "$VENV/bin/python" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
else
  "$VENV/bin/python" -m pip install torch torchaudio
fi
"$VENV/bin/python" -m pip install -r "$(dirname "$0")/requirements.txt"
echo "installed: $VENV"

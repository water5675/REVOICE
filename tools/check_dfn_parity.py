#!/usr/bin/env python3
"""CI diagnostic: C++ DeepFilterNet3 stream (revoice_cli dfn) must match the Python ONNX Runtime reference."""
import subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from audio_utils import load, save
from prepare_models import Streamer

cli, model, wav = sys.argv[1], sys.argv[2], sys.argv[3]
x, sr = load(wav, mono=True); x = x[0][: 48000 * 4]
save("/tmp/dfn_in.wav", x, 48000)
print(subprocess.run([cli, "dfn", "--in", "/tmp/dfn_in.wav", "--out", "/tmp/dfn_cpp.wav"], capture_output=True, text=True).stdout)
y_cpp = load("/tmp/dfn_cpp.wav")[0][0]
y_py = Streamer(model).run(x)
m = min(len(y_cpp), len(y_py))
err = np.max(np.abs(y_cpp[:m] - y_py[:m])); pk = np.max(np.abs(y_py[:m]))
print(f"C++ vs Python DFN: max abs diff {err:.3e} (peak {pk:.3f}), rms cpp {np.sqrt(np.mean(y_cpp**2)):.4f} py {np.sqrt(np.mean(y_py**2)):.4f}")
sys.exit(0 if err < 1e-3 * max(pk, 1e-3) + 1e-4 else 1)

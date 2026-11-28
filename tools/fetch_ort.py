#!/usr/bin/env python3
"""Download the official ONNX Runtime binaries + C/C++ headers from NuGet (CI helper).

  python tools/fetch_ort.py <version|auto> <linux|win-cpu|win-gpu> <out_dir>

Result layout:  out_dir/include/*.h, out_dir/lib/<native libraries>, out_dir/LICENSE, ThirdPartyNotices.txt

NuGet is used because github.com/microsoft/onnxruntime (and its release downloads) has been
unavailable since Nov 2026; the signed NuGet packages are Microsoft's official distribution.
  CPU : Microsoft.ML.OnnxRuntime              (runtimes/win-x64, runtimes/linux-x64, build/native/include)
  CUDA: Microsoft.ML.OnnxRuntime.Gpu.Windows  (onnxruntime.dll + onnxruntime_providers_cuda.dll + _shared)
"""
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

FLAT = "https://api.nuget.org/v3-flatcontainer"
CPU, GPU = "microsoft.ml.onnxruntime", "microsoft.ml.onnxruntime.gpu.windows"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "revoice-ci"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def versions(pkg):
    return json.loads(get(f"{FLAT}/{pkg}/index.json"))["versions"]


def stable(v):
    return "-" not in v


def vkey(v):
    return tuple(int(x) for x in v.split("."))


def nupkg(pkg, ver):
    print(f"downloading {pkg} {ver}")
    return zipfile.ZipFile(io.BytesIO(get(f"{FLAT}/{pkg}/{ver}/{pkg}.{ver}.nupkg")))


def main():
    ver, kind, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    if ver == "auto":
        common = set(filter(stable, versions(CPU))) & set(filter(stable, versions(GPU)))
        ver = max(common, key=vkey)
        print("resolved ONNX Runtime version:", ver)
    shutil.rmtree(out, ignore_errors=True)
    (out / "include").mkdir(parents=True)
    (out / "lib").mkdir()

    cpu = nupkg(CPU, ver)
    native = {"linux": "runtimes/linux-x64/native/", "win-cpu": "runtimes/win-x64/native/", "win-gpu": None}[kind]
    for n in cpu.namelist():
        if n.startswith("build/native/include/") and n.endswith(".h"):
            (out / "include" / Path(n).name).write_bytes(cpu.read(n))
        elif native and n.startswith(native) and not n.endswith("/"):
            (out / "lib" / Path(n).name).write_bytes(cpu.read(n))
        elif n in ("LICENSE", "LICENSE.txt", "ThirdPartyNotices.txt"):
            (out / Path(n).name).write_bytes(cpu.read(n))
    if kind == "win-gpu":
        gpu = nupkg(GPU, ver)
        for n in gpu.namelist():
            if n.startswith("runtimes/win-x64/native/") and not n.endswith("/"):
                (out / "lib" / Path(n).name).write_bytes(gpu.read(n))
    if kind == "linux":
        so = sorted((out / "lib").glob("libonnxruntime.so*"))
        if so and not (out / "lib" / "libonnxruntime.so").exists():
            shutil.copy(so[0], out / "lib" / "libonnxruntime.so")
    if not (out / "include" / "onnxruntime_cxx_api.h").exists():
        sys.exit("headers missing from NuGet package")
    (out / "VERSION").write_text(ver)
    print("ok:", out, sorted(p.name for p in (out / "lib").iterdir()))


if __name__ == "__main__":
    main()

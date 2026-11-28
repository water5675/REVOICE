#!/usr/bin/env python3
"""Download an ONNX Runtime release package (CI helper).

  python tools/fetch_ort.py <version> <linux|win-cpu|win-gpu> <out_dir>

Resolves the asset from the GitHub release (names changed across versions, e.g. -gpu- vs
-gpu_cuda12-), falls back to known URL patterns, extracts, and moves the package root to out_dir.
"""
import io
import json
import re
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ver, kind, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "revoice-ci", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


if ver == "auto":
    # newest stable release that ships the Linux CPU, Windows CPU and Windows CUDA packages
    rels = json.loads(_get("https://api.github.com/repos/microsoft/onnxruntime/releases?per_page=30"))
    for r in rels:
        if r.get("prerelease") or r.get("draft"):
            continue
        v = r["tag_name"].lstrip("v")
        names = {a["name"] for a in r.get("assets", [])}
        has = lambda pats: any(re.match(p, n) for p in pats for n in names)
        e = re.escape(v)
        if has([rf"^onnxruntime-linux-x64-{e}\.tgz$"]) and has([rf"^onnxruntime-win-x64-{e}\.zip$"]) \
                and has([rf"^onnxruntime-win-x64-gpu(_cuda12)?-{e}\.zip$"]):
            ver = v
            break
    else:
        sys.exit("no suitable ONNX Runtime release found")
    print("resolved ONNX Runtime version:", ver)

patterns = {
    "linux": [rf"^onnxruntime-linux-x64-{re.escape(ver)}\.tgz$"],
    "win-cpu": [rf"^onnxruntime-win-x64-{re.escape(ver)}\.zip$"],
    "win-gpu": [rf"^onnxruntime-win-x64-gpu_cuda12-{re.escape(ver)}\.zip$", rf"^onnxruntime-win-x64-gpu-{re.escape(ver)}\.zip$"],
}[kind]
base = f"https://github.com/microsoft/onnxruntime/releases/download/v{ver}/"
fallback = {
    "linux": [f"onnxruntime-linux-x64-{ver}.tgz"],
    "win-cpu": [f"onnxruntime-win-x64-{ver}.zip"],
    "win-gpu": [f"onnxruntime-win-x64-gpu_cuda12-{ver}.zip", f"onnxruntime-win-x64-gpu-{ver}.zip"],
}[kind]


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "revoice-ci"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


urls = []
try:
    rel = json.loads(get(f"https://api.github.com/repos/microsoft/onnxruntime/releases/tags/v{ver}"))
    names = [a["name"] for a in rel.get("assets", [])]
    print("release assets:", [n for n in names if "win" in n or "linux-x64" in n])
    for p in patterns:
        urls += [a["browser_download_url"] for a in rel.get("assets", []) if re.match(p, a["name"])]
except Exception as e:
    print("release API unavailable:", e)
urls += [base + f for f in fallback]

data = None
for u in urls:
    try:
        print("trying", u)
        data = get(u)
        break
    except Exception as e:
        print("  failed:", e)
if data is None:
    sys.exit(f"could not download ONNX Runtime {ver} ({kind})")

tmp = out.with_name(out.name + "-x")
shutil.rmtree(tmp, ignore_errors=True)
tmp.mkdir(parents=True)
if u.endswith(".tgz"):
    tarfile.open(fileobj=io.BytesIO(data), mode="r:gz").extractall(tmp)
else:
    zipfile.ZipFile(io.BytesIO(data)).extractall(tmp)
root = next(tmp.iterdir())
shutil.rmtree(out, ignore_errors=True)
shutil.move(str(root), str(out))
print("ok:", out, sorted(p.name for p in (out / "lib").iterdir()))

"""Clean musical-vocal dataset with on-the-fly realistic degradation."""
import zlib

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from torch.utils.data import Dataset

from .degrade import Degrader, DegradeConfig, list_audio, SR


class VocalDataset(Dataset):
    """
    clean_dir: folder (recursive) of CLEAN, dry or intentionally-processed vocal stems (wav/flac).
    Splits by file hash so validation files are never seen in training.
    """

    def __init__(self, clean_dir, split="train", seconds=3.0, items_per_epoch=20000, val_fraction=0.05,
                 degrade_cfg: DegradeConfig = None, seed=0):
        files = list_audio(clean_dir)
        if not files:
            raise FileNotFoundError(f"no .wav/.flac files under {clean_dir}")
        is_val = lambda f: (zlib.crc32(f.encode()) % 1000) < val_fraction * 1000
        self.files = [f for f in files if is_val(f) == (split == "val")] or files[:1]
        self.seg = int(seconds * SR)
        self.n = items_per_epoch if split == "train" else max(64, 8 * len(self.files))
        self.cfg = degrade_cfg or DegradeConfig()
        self.split, self.seed = split, seed
        self._cache = {}

    def __len__(self):
        return self.n

    def _load(self, f):
        if f not in self._cache:
            x, sr = sf.read(f, dtype="float32", always_2d=True)
            x = x.mean(axis=1)
            if sr != SR:
                g = np.gcd(sr, SR)
                x = signal.resample_poly(x, SR // g, sr // g).astype(np.float32)
            if len(self._cache) < 256:
                self._cache[f] = x
            return x
        return self._cache[f]

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.split == "train" else self.seed + i)
        for _ in range(20):
            x = self._load(self.files[rng.integers(len(self.files))])
            if len(x) < self.seg:
                x = np.pad(x, (0, self.seg - len(x)))
            s = int(rng.integers(0, len(x) - self.seg + 1))
            clean = x[s:s + self.seg]
            if np.sqrt(np.mean(clean ** 2)) > 1e-3:   # skip silence
                break
        deg, tgt = Degrader(self.cfg, seed=int(rng.integers(1 << 31)))(clean)
        return torch.from_numpy(deg), torch.from_numpy(tgt)

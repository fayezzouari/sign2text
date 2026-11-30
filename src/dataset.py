"""PyTorch dataset over a preprocessed cache, with signer-based splits."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import landmarks as L
from .augment import Augmenter
from .preprocess import make_features


@dataclass
class Cache:
    X: np.ndarray  # [N, T, P, 2] float16 (memory-mapped)
    lengths: np.ndarray  # [N]
    labels: np.ndarray  # [N]
    signers: np.ndarray  # [N] str
    label_names: list[str]

    @classmethod
    def load(cls, root: str | Path) -> "Cache":
        root = Path(root)
        meta = json.loads((root / "meta.json").read_text())
        return cls(
            X=np.load(root / "X.npy", mmap_mode="r"),
            lengths=np.load(root / "lengths.npy").astype(np.int64),
            labels=np.load(root / "labels.npy"),
            signers=np.load(root / "signers.npy"),
            label_names=meta["label_names"],
        )


def signer_split(signers: np.ndarray, n_val: int, n_test: int, seed: int,
                 val_signers=None, test_signers=None) -> dict[str, np.ndarray]:
    """Index arrays for train/val/test with no signer shared between splits.

    Explicit `val_signers` / `test_signers` lists win over the random choice.
    """
    uniq = np.array(sorted(set(signers.tolist())))
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(uniq))
    test = [str(s) for s in test_signers] if test_signers else order[:n_test]
    rest = [s for s in order if s not in test]
    val = [str(s) for s in val_signers] if val_signers else rest[:n_val]
    train = [s for s in uniq if s not in set(test) | set(val)]
    if not train:
        raise ValueError("no signers left for training; lower n_val / n_test")
    out = {}
    for name, group in [("train", train), ("val", val), ("test", test)]:
        out[name] = np.flatnonzero(np.isin(signers, group))
    out["signers"] = {"train": list(map(str, train)), "val": list(map(str, val)), "test": list(map(str, test))}
    return out


def limit_clips_per_sign(indices: np.ndarray, labels: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Keep at most k random clips per sign (experiment 6: 2 / 5 / 10 clips per sign)."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(labels[indices]):
        idx = indices[labels[indices] == c]
        keep.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
    return np.sort(np.concatenate(keep))


class SignDataset(Dataset):
    def __init__(self, cache: Cache, indices: np.ndarray, groups: list[str],
                 label_map: dict[int, int] | None = None, augment: Augmenter | None = None,
                 motion_lags=()):
        self.cache = cache
        self.indices = np.asarray(indices)
        self.point_idx = L.select_points(groups)
        self.label_map = label_map
        self.augment = augment
        self.motion_lags = tuple(int(k) for k in motion_lags or ())

    @property
    def feature_dim(self) -> int:
        return len(self.point_idx) * 2 * (1 + len(self.motion_lags))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        clip = np.asarray(self.cache.X[j], dtype=np.float32)
        length = int(self.cache.lengths[j])
        if self.augment is not None:
            clip, length = self.augment(clip, length)
        x = make_features(clip, length, self.point_idx, self.motion_lags)
        mask = np.arange(len(x)) < max(length, 1)  # never fully empty
        y = int(self.cache.labels[j])
        if self.label_map is not None:
            y = self.label_map[y]
        return torch.from_numpy(x), torch.from_numpy(mask), y


def worker_init_fn(_worker_id: int) -> None:
    """Give each DataLoader worker its own augmentation RNG stream."""
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    if getattr(ds, "augment", None) is not None:
        ds.augment.rng = np.random.default_rng(torch.initial_seed() % 2**32)

"""Shared preprocessing: raw landmarks [T, P, 3] -> normalized clip [64, P, 2] + length.

The same `preprocess_clip` runs in training (via the cache built here) and in the
live app, so the model always gets identical features.

CLI (builds the cache once, e.g. in the 01_preprocess Kaggle notebook):

    python -m src.preprocess islr --root /kaggle/input/asl-signs --out /kaggle/working/islr-processed
    python -m src.preprocess tunisian --root /kaggle/input/tunisian-signs --out /kaggle/working/tn-processed

Output folder: X.npy [N, 64, P, 2] float16, lengths.npy [N], labels.npy [N],
signers.npy [N] (string ids), meta.json (label names, frame count, layout).
Splits by signer are made at load time (see dataset.py), so one cache serves
every experiment.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import landmarks as L

NUM_FRAMES = 64
CLIP_VALUE = 10.0


def normalize(raw: np.ndarray) -> np.ndarray:
    """Center each frame on the mid-shoulder point and divide by shoulder width.

    raw: [T, P, 3] with NaN for missing points. Returns [T, P, 2] (z dropped).
    Frames where the shoulders are missing borrow the clip's median center/width.
    """
    xy = raw[..., :2].astype(np.float32)
    ls, rs = xy[:, L.L_SHOULDER], xy[:, L.R_SHOULDER]
    center = (ls + rs) / 2
    width = np.linalg.norm(ls - rs, axis=-1)
    ok = np.isfinite(center).all(-1) & np.isfinite(width) & (width > 1e-3)
    if ok.any():
        center[~ok] = np.median(center[ok], axis=0)
        width[~ok] = np.median(width[ok])
    else:  # no shoulders anywhere: fall back to the spread of all visible points
        with np.errstate(all="ignore"):
            c = np.nanmean(xy.reshape(-1, 2), axis=0)
            s = np.nanstd(xy.reshape(-1, 2)) * 2
        center[:] = np.nan_to_num(c, nan=0.5)
        width[:] = s if np.isfinite(s) and s > 1e-3 else 1.0
    return (xy - center[:, None, :]) / width[:, None, None]


def drop_handless_frames(xy: np.ndarray) -> np.ndarray:
    """Remove frames where both hands are missing (keep all if none has a hand)."""
    has_hand = np.isfinite(xy[:, L.HANDS]).any(axis=(1, 2))
    return xy[has_hand] if has_hand.any() else xy


def resample(xy: np.ndarray, num_frames: int = NUM_FRAMES) -> tuple[np.ndarray, int]:
    """Down-sample long clips to `num_frames` (nearest frame), zero-pad short ones."""
    t = len(xy)
    if t > num_frames:
        idx = np.round(np.linspace(0, t - 1, num_frames)).astype(int)
        xy, t = xy[idx], num_frames
    out = np.zeros((num_frames,) + xy.shape[1:], dtype=np.float32)
    out[:t] = xy
    return out, t


def preprocess_clip(raw: np.ndarray, num_frames: int = NUM_FRAMES) -> tuple[np.ndarray, int]:
    """raw [T, P, 3] (NaN = missing) -> (clip [num_frames, P, 2], valid length).

    Missing points become 0 after normalization; padding is described by `length`
    (mask = arange(num_frames) < length).
    """
    if raw.ndim != 3 or raw.shape[1] != L.N_POINTS:
        raise ValueError(f"expected [T, {L.N_POINTS}, 3], got {raw.shape}")
    if len(raw) == 0:
        return np.zeros((num_frames, L.N_POINTS, 2), np.float32), 0
    xy = drop_handless_frames(normalize(raw))
    xy, length = resample(xy, num_frames)
    xy = np.clip(np.nan_to_num(xy, nan=0.0), -CLIP_VALUE, CLIP_VALUE)
    return xy.astype(np.float32), length


def to_features(clip: np.ndarray, point_idx: np.ndarray | None = None) -> np.ndarray:
    """[..., T, P, 2] -> [..., T, F] using a subset of points (see landmarks.select_points)."""
    if point_idx is not None:
        clip = clip[..., point_idx, :]
    return clip.reshape(*clip.shape[:-2], -1)


def motion(clip: np.ndarray, length: int, lag: int) -> np.ndarray:
    """Per-point displacement over `lag` frames: clip[t] - clip[t - lag], [T, P, 2].

    Zero for the first `lag` frames, for padding, and wherever either frame is
    missing the point (missing points are stored as exactly (0, 0)).
    """
    d = np.zeros_like(clip)
    if length > lag:
        cur, prev = clip[lag:length], clip[: length - lag]
        present = ~(cur == 0).all(-1) & ~(prev == 0).all(-1)
        d[lag:length] = np.where(present[..., None], cur - prev, 0.0)
    return d


def make_features(clip: np.ndarray, length: int, point_idx: np.ndarray | None = None,
                  motion_lags=()) -> np.ndarray:
    """Model input for one clip: positions (+ motion for each lag) -> [T, F].

    F = 2 * points * (1 + len(motion_lags)). Used by training and the live app.
    """
    if point_idx is not None:
        clip = clip[:, point_idx, :]
    parts = [clip] + [motion(clip, length, int(k)) for k in motion_lags]
    return np.concatenate(parts, axis=-1).reshape(len(clip), -1).astype(np.float32)


# ----------------------------------------------------------------------------- cache builders

def _save(out: Path, clips, lengths, labels, signers, label_names, source: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", np.stack(clips).astype(np.float16))
    np.save(out / "lengths.npy", np.asarray(lengths, dtype=np.int16))
    np.save(out / "labels.npy", np.asarray(labels, dtype=np.int64))
    np.save(out / "signers.npy", np.asarray(signers, dtype=str))
    meta = {
        "source": source,
        "num_frames": NUM_FRAMES,
        "num_points": L.N_POINTS,
        "label_names": list(label_names),
        "num_clips": len(clips),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"saved {len(clips)} clips, {len(label_names)} signs -> {out}")


def _islr_one(path: str):
    import pandas as pd

    df = pd.read_parquet(path, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    return preprocess_clip(L.parquet_to_array(df))


def build_islr(root: Path, out: Path, workers: int, limit: int | None) -> None:
    import pandas as pd
    from multiprocessing import Pool

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        def tqdm(x, **_):
            return x

    meta = pd.read_csv(root / "train.csv")
    if limit:
        meta = meta.iloc[:limit]
    sign_map = json.loads((root / "sign_to_prediction_index_map.json").read_text())
    label_names = [s for s, _ in sorted(sign_map.items(), key=lambda kv: kv[1])]
    paths = [str(root / p) for p in meta["path"]]
    with Pool(workers) as pool:
        results = list(tqdm(pool.imap(_islr_one, paths, chunksize=64), total=len(paths)))
    clips, lengths = zip(*results)
    labels = meta["sign"].map(sign_map).to_numpy()
    signers = meta["participant_id"].astype(str).to_numpy()
    _save(out, clips, lengths, labels, signers, label_names, "islr")


def build_tunisian(root: Path, out: Path) -> None:
    """Folder written by tools/record.py: metadata.csv (path, sign, signer) + .npy clips."""
    import pandas as pd

    meta = pd.read_csv(root / "metadata.csv")
    # clips redone in the recorder: keep the last row per file, drop deleted files
    meta = meta.drop_duplicates("path", keep="last")
    meta = meta[[(root / p).exists() for p in meta["path"]]].reset_index(drop=True)
    label_names = sorted(meta["sign"].unique())
    to_idx = {s: i for i, s in enumerate(label_names)}
    clips, lengths = [], []
    for p in meta["path"]:
        clip, n = preprocess_clip(np.load(root / p))
        clips.append(clip)
        lengths.append(n)
    labels = meta["sign"].map(to_idx).to_numpy()
    signers = meta["signer"].astype(str).to_numpy()
    _save(out, clips, lengths, labels, signers, label_names, "tunisian")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["islr", "tunisian"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--limit", type=int, default=None, help="only the first N clips (quick test)")
    args = ap.parse_args()
    if args.source == "islr":
        build_islr(args.root, args.out, args.workers, args.limit)
    else:
        build_tunisian(args.root, args.out)


if __name__ == "__main__":
    main()

"""Augmentations on one normalized clip [T, P, 2] with `length` valid frames.

All functions take and return (clip, length) and operate on numpy arrays.
Coordinates are centered on the mid-shoulder point, so flips, rotations and
scaling are about the body center.
"""
from __future__ import annotations

import numpy as np

from . import landmarks as L


def _valid(clip, length):
    return clip[:length]


def _repack(frames: np.ndarray, num_frames: int) -> tuple[np.ndarray, int]:
    out = np.zeros((num_frames,) + frames.shape[1:], dtype=np.float32)
    n = min(len(frames), num_frames)
    out[:n] = frames[:n]
    return out, n


def _missing_mask(frames: np.ndarray) -> np.ndarray:
    """Points stored as exactly (0, 0) are missing; keep them at 0 after transforms."""
    return (frames == 0).all(-1)


def mirror(clip, length):
    """Left/right flip: negate x and swap left/right body parts."""
    out = clip.copy()
    out[:length, :, 0] *= -1
    out[:length] = out[:length, L.MIRROR_PERM]
    return out, length


def affine(clip, length, rng, scale=(0.8, 1.2), rotate_deg=15.0, shift=0.1):
    frames = _valid(clip, length).copy()
    missing = _missing_mask(frames)
    s = rng.uniform(*scale)
    a = np.deg2rad(rng.uniform(-rotate_deg, rotate_deg))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)
    frames = frames @ rot.T * s + rng.uniform(-shift, shift, size=2).astype(np.float32)
    frames[missing] = 0
    out = clip.copy()
    out[:length] = frames
    return out, length


def speed(clip, length, rng, low=0.8, high=1.2):
    """Play the sign faster or slower by resampling its valid frames."""
    if length < 2:
        return clip, length
    new_len = int(np.clip(round(length / rng.uniform(low, high)), 2, len(clip)))
    idx = np.round(np.linspace(0, length - 1, new_len)).astype(int)
    return _repack(clip[idx], len(clip))


def frame_drop(clip, length, rng, p=0.1):
    if length < 8:
        return clip, length
    keep = rng.random(length) > p
    if keep.sum() < 4:
        return clip, length
    return _repack(clip[:length][keep], len(clip))


def landmark_dropout(clip, length, rng, p_point=0.05, p_hand=0.05):
    """Zero random points, and sometimes a whole hand for the whole clip."""
    out = clip.copy()
    drop = rng.random((length, clip.shape[1])) < p_point
    out[:length][drop] = 0
    if rng.random() < p_hand:
        hand = L.LEFT_HAND if rng.random() < 0.5 else L.RIGHT_HAND
        out[:length, hand] = 0
    return out, length


class Augmenter:
    """Applies the configured augmentations, each with its own probability.

    cfg keys (any can be omitted or set to 0 to disable, which is how the
    one-at-a-time ablation of experiment 3 is run):
        mirror, affine, speed, frame_drop, landmark_dropout  -> probabilities
    """

    DEFAULTS = {"mirror": 0.5, "affine": 0.8, "speed": 0.5, "frame_drop": 0.3, "landmark_dropout": 0.3}

    def __init__(self, cfg: dict | None, seed: int | None = None):
        cfg = dict(self.DEFAULTS if cfg is None else cfg)
        self.enabled = bool(cfg.pop("enabled", True))
        self.p = {k: float(cfg.get(k, 0.0)) for k in self.DEFAULTS}
        self.rng = np.random.default_rng(seed)

    def __call__(self, clip: np.ndarray, length: int) -> tuple[np.ndarray, int]:
        if not self.enabled or length == 0:
            return clip, length
        r = self.rng
        if r.random() < self.p["mirror"]:
            clip, length = mirror(clip, length)
        if r.random() < self.p["speed"]:
            clip, length = speed(clip, length, r)
        if r.random() < self.p["frame_drop"]:
            clip, length = frame_drop(clip, length, r)
        if r.random() < self.p["affine"]:
            clip, length = affine(clip, length, r)
        if r.random() < self.p["landmark_dropout"]:
            clip, length = landmark_dropout(clip, length, r)
        return clip, length

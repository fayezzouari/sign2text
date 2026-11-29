"""Thin wrapper around MediaPipe Holistic for the recorder and the live app.

Uses the legacy `mp.solutions.holistic` API when the installed MediaPipe still
has it (that is what produced the ISLR data), and otherwise the Tasks API
`HolisticLandmarker`, which needs a model file (downloaded on first use).
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import numpy as np

from .landmarks import holistic_to_array

TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)
DEFAULT_TASK_PATH = Path(__file__).resolve().parent.parent / "models" / "holistic_landmarker.task"


class HolisticTracker:
    def __init__(self, task_path: Path | str = DEFAULT_TASK_PATH):
        import mediapipe as mp

        self._mp = mp
        self.legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic")
        if self.legacy:
            self._model = mp.solutions.holistic.Holistic(
                model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5
            )
        else:
            from mediapipe.tasks.python import BaseOptions, vision

            task_path = Path(task_path)
            if not task_path.exists():
                task_path.parent.mkdir(parents=True, exist_ok=True)
                print(f"downloading {TASK_URL} -> {task_path}")
                urllib.request.urlretrieve(TASK_URL, task_path)
            opts = vision.HolisticLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(task_path)),
                running_mode=vision.RunningMode.VIDEO,
            )
            self._model = vision.HolisticLandmarker.create_from_options(opts)
            self._t0 = time.monotonic()
            self._last_ts = -1

    def process(self, frame_bgr: np.ndarray):
        """Run on one un-mirrored BGR frame. Returns (raw result, [P, 3] array)."""
        rgb = frame_bgr[:, :, ::-1].copy()
        if self.legacy:
            res = self._model.process(rgb)
        else:
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            ts = max(int((time.monotonic() - self._t0) * 1000), self._last_ts + 1)
            self._last_ts = ts
            res = self._model.detect_for_video(img, ts)
        return res, holistic_to_array(res)

    def close(self) -> None:
        self._model.close()


def draw_skeleton(image: np.ndarray, points: np.ndarray, mirrored: bool = False) -> None:
    """Draw kept landmarks ([P, 3], normalized coords) on a BGR image in place."""
    import cv2

    from . import landmarks as L

    h, w = image.shape[:2]
    colors = {"left": (80, 200, 80), "right": (80, 80, 230), "lips": (200, 160, 60), "pose": (200, 200, 200)}
    hand_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                  (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
                  (18, 19), (19, 20), (0, 17)]

    def px(i):
        x, y = points[i, 0], points[i, 1]
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        if mirrored:
            x = 1 - x
        return int(x * w), int(y * h)

    for base, key in [(0, "left"), (21, "right")]:
        for a, b in hand_edges:
            pa, pb = px(base + a), px(base + b)
            if pa and pb:
                cv2.line(image, pa, pb, colors[key], 2)
    for i in L.LIPS_IDX:
        p = px(i)
        if p:
            cv2.circle(image, p, 1, colors["lips"], -1)
    pose = L.POSE_IDX
    for a, b in [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]:
        pa, pb = px(pose[a]), px(pose[b])
        if pa and pb:
            cv2.line(image, pa, pb, colors["pose"], 2)

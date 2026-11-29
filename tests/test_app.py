"""Segmenter logic of the live app (no camera needed)."""
import numpy as np

from app.live import Segmenter
from src import landmarks as L


def frame(hand_x=None):
    pts = np.full((L.N_POINTS, 3), np.nan, np.float32)
    if hand_x is not None:
        pts[L.RIGHT_HAND, 0] = hand_x
        pts[L.RIGHT_HAND, 1] = 0.5
    return pts


def test_segment_ends_after_stillness():
    seg = Segmenter(fps=30, still_s=0.5, min_frames=8)
    out = [seg.push(frame()) for _ in range(10)]  # no hands
    out += [seg.push(frame(0.3 + 0.01 * i)) for i in range(20)]  # moving hand
    out += [seg.push(frame(0.5)) for _ in range(20)]  # still hand
    segments = [s for s in out if s is not None]
    assert len(segments) == 1
    assert 18 <= len(segments[0]) <= 22  # trailing still frames are trimmed


def test_short_twitch_ignored():
    seg = Segmenter(fps=30, min_frames=8)
    out = [seg.push(frame(0.3 + 0.01 * i)) for i in range(3)] + [seg.push(frame()) for _ in range(30)]
    assert all(s is None for s in out)

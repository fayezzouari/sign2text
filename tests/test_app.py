"""Real-time engine of the live app (no camera or model file needed)."""
import numpy as np

from app.live import SignEngine, resample_to_fps
from src import landmarks as L


class FakeRecognizer:
    """Confidence in 'hello' grows with the number of frames it sees."""

    names = ["hello", "bye"]

    def __init__(self, full_conf_at=12):
        self.full = full_conf_at
        self.calls = 0

    def probs(self, raw):
        self.calls += 1
        c = min(0.95, 0.4 + 0.55 * len(raw) / self.full)
        return np.array([c, 1 - c])

    def top(self, p, k=3):
        idx = np.argsort(-p)[:k]
        return [(self.names[i], float(p[i])) for i in idx]


def frame(hand_x=None):
    pts = np.full((L.N_POINTS, 3), np.nan, np.float32)
    if hand_x is not None:
        pts[L.RIGHT_HAND, 0] = hand_x
        pts[L.RIGHT_HAND, 1] = 0.5
    return pts


def stream(engine, frames, fps=30.0):
    return [(i, ev) for i, f in enumerate(frames) if (ev := engine.push(f, i / fps)) is not None]


def test_early_commit_before_hands_stop():
    eng = SignEngine(FakeRecognizer(full_conf_at=12), early_conf=0.85, stable=3, every=2)
    frames = [frame()] * 5 + [frame(0.3 + 0.01 * i) for i in range(40)] + [frame(0.7)] * 20
    events = stream(eng, frames)
    assert len(events) == 1  # committed once, no second word at the end of the same sign
    i, ev = events[0]
    assert ev.early and ev.word == "hello"
    assert i < 5 + 40  # decided while the hand was still moving


def test_commit_at_end_when_hands_hold_still():
    eng = SignEngine(FakeRecognizer(full_conf_at=40), early_conf=0.99, threshold=0.5, hold_s=0.6)
    frames = [frame(0.3 + 0.01 * i) for i in range(20)] + [frame(0.5)] * 40
    events = stream(eng, frames)
    assert len(events) == 1
    i, ev = events[0]
    assert not ev.early and ev.word == "hello"
    assert 20 + 16 <= i <= 20 + 20  # ~0.6 s of still, visible hands at 30 fps
    assert ev.decision_ms >= 550


def test_brief_tracking_dropout_does_not_split_a_sign():
    eng = SignEngine(FakeRecognizer(full_conf_at=40), early_conf=0.99, threshold=0.5, gone_s=0.4)
    moving = [frame(0.3 + 0.01 * i) for i in range(30)]
    frames = moving[:15] + [frame()] * 5 + moving[15:] + [frame()] * 30  # 5-frame hand dropout
    events = stream(eng, frames)
    assert len(events) == 1 and events[0][1].word == "hello"
    assert 35 + 11 <= events[0][0] <= 35 + 14  # hands leave at frame 35; ends ~0.4 s later


def test_low_confidence_shows_question_mark():
    eng = SignEngine(FakeRecognizer(full_conf_at=1000), early_conf=0.99, threshold=0.9)
    frames = [frame(0.3 + 0.01 * i) for i in range(20)] + [frame()] * 30
    (_, ev), = stream(eng, frames)
    assert ev.word is None


def test_short_twitch_ignored():
    eng = SignEngine(FakeRecognizer(), min_frames=6)
    frames = [frame(0.3 + 0.01 * i) for i in range(3)] + [frame()] * 30
    assert stream(eng, frames) == []


def test_resample_to_fps_matches_training_speed():
    frames = [np.full((L.N_POINTS, 3), i, np.float32) for i in range(15)]
    times = [i / 15 for i in range(15)]  # a slow 15 fps webcam, ~1 s
    out = resample_to_fps(frames, times, 30.0)
    assert 28 <= len(out) <= 30
    assert out[0, 0, 0] == 0 and out[-1, 0, 0] == 14

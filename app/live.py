"""Real-time sign recognition: webcam -> MediaPipe Holistic -> ONNX transformer -> caption + speech.

    python app/live.py                                  # webcam 0, app/model.onnx
    python app/live.py --video clip.mp4                 # a video file instead of the webcam
    python app/live.py --benchmark 300 --no-window      # print per-stage latency and exit
    python app/live.py --tts none --early-conf 0.8

Low-latency design
  * A capture thread always holds only the newest frame; stale frames are dropped,
    so tracking never works on a backlog.
  * MediaPipe runs on a downscaled frame (--track-width) in VIDEO mode.
  * The model (~1 ms) runs every --every frames while a sign is in progress. A word is
    committed EARLY as soon as the same prediction stays above --early-conf for
    --stable runs, without waiting for the hands to stop; otherwise it is committed
    when the hands leave the frame (--gone) or hold still (--hold).
  * ONNX Runtime uses one thread, so it does not compete with MediaPipe for cores.

Keys: q quit · c clear · s speak sentence · d debug panel · p push-to-sign mode
      space (push-to-sign) start / end a sign
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import landmarks as L  # noqa: E402
from src.preprocess import make_features, preprocess_clip  # noqa: E402

TRAIN_FPS = 30.0  # ISLR clips: median ~28 frames per ~1 s sign


# ----------------------------------------------------------------------------- capture

class Camera:
    """Reads frames on a background thread and keeps only the newest one."""

    def __init__(self, source, width: int = 640, height: int = 480):
        import cv2

        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video source {source!r}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cond = threading.Condition()
        self._frame, self._t, self._id, self._seen = None, 0.0, 0, 0
        self.running = True
        self.dropped = 0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.running = False
                break
            with self._cond:
                if self._id > self._seen:
                    self.dropped += 1
                self._frame, self._t, self._id = frame, time.perf_counter(), self._id + 1
                self._cond.notify()
        with self._cond:
            self._cond.notify_all()

    def read(self, timeout: float = 1.0):
        """Newest unseen frame and its capture time, or (None, None) when the stream ended."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._id > self._seen or not self.running, timeout):
                return None, None
            if self._id == self._seen:
                return None, None
            self._seen = self._id
            return self._frame, self._t

    def close(self):
        self.running = False
        self.cap.release()


class VideoFile:
    """Every frame of a file, with timestamps from its own frame rate (for tests/benchmarks)."""

    def __init__(self, path: str):
        import cv2

        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n, self.dropped, self.running = 0, 0, True

    def read(self, timeout: float = 1.0):
        ok, frame = self.cap.read()
        if not ok:
            self.running = False
            return None, None
        self.n += 1
        return frame, time.perf_counter()

    def close(self):
        self.cap.release()


# ----------------------------------------------------------------------------- model

class Recognizer:
    def __init__(self, model_path: Path, threads: int = 1):
        import onnxruntime as ort

        meta = json.loads(model_path.with_suffix(".json").read_text())
        self.names = meta["label_names"]
        self.point_idx = np.array(meta["point_idx"])
        self.motion_lags = meta.get("motion_lags", [])
        self.num_frames = meta["num_frames"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self._mask = np.zeros((1, self.num_frames), dtype=bool)
        for _ in range(5):  # warm up
            self.probs(np.zeros((10, L.N_POINTS, 3), np.float32))

    def probs(self, raw: np.ndarray) -> np.ndarray:
        """raw [T, P, 3] (NaN = missing) -> class probabilities."""
        clip, length = preprocess_clip(raw, self.num_frames)
        x = make_features(clip, length, self.point_idx, self.motion_lags)[None]
        self._mask[:] = False
        self._mask[0, : max(length, 1)] = True
        logits = self.sess.run(None, {"x": x, "mask": self._mask})[0][0]
        p = np.exp(logits - logits.max())
        return p / p.sum()

    def top(self, p: np.ndarray, k: int = 3):
        idx = np.argsort(-p)[:k]
        return [(self.names[i], float(p[i])) for i in idx]


def resample_to_fps(frames: list[np.ndarray], times: list[float], fps: float = TRAIN_FPS) -> np.ndarray:
    """Pick frames on a fixed `fps` time grid so a slow webcam matches the training speed."""
    t = np.asarray(times)
    if len(t) < 2 or t[-1] <= t[0]:
        return np.stack(frames)
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / fps)
    idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    prev = np.clip(idx - 1, 0, len(t) - 1)
    idx = np.where(np.abs(t[prev] - grid) < np.abs(t[idx] - grid), prev, idx)
    return np.stack([frames[i] for i in idx])


# ----------------------------------------------------------------------------- sign engine

@dataclass
class Event:
    word: str | None  # None = not confident ("?")
    top3: list
    early: bool  # committed before the hands stopped
    decision_ms: float  # from the last informative frame to the decision


@dataclass
class SignEngine:
    """Segments the landmark stream into signs and decides each word as early as possible.

    Call push(points, t) once per tracked frame. Segments mimic the training clips,
    which hold every frame where a hand is visible:
      * a sign starts when a visible hand moves, and includes the frames with hands
        from the last `pre_roll_s` seconds;
      * it ends when the hands are gone for `gone_s`, or visible but still for `hold_s`
        (a hold inside a sign is shorter), or after `max_s`.
    While a sign lasts, the model runs every `every` frames; a word is committed early
    when the same top-1 stays >= early_conf for `stable` runs. Otherwise the whole
    segment is classified at the end and shown if top-1 >= threshold.
    """

    recognizer: Recognizer
    threshold: float = 0.6
    early_conf: float = 0.8
    stable: int = 3
    every: int = 2
    gone_s: float = 0.4
    hold_s: float = 0.6
    pre_roll_s: float = 0.5
    trim_still: bool = False
    motion_thresh: float = 0.004
    min_frames: int = 6
    max_s: float = 4.0
    fps: float = TRAIN_FPS

    active: bool = False
    frames: list = field(default_factory=list)
    times: list = field(default_factory=list)
    recent: deque = field(default_factory=lambda: deque(maxlen=64))
    last_motion_t: float = 0.0
    last_hand_t: float = 0.0
    n_hand: int = 0
    prev_hands: np.ndarray | None = None
    committed: bool = False
    streak: tuple = (None, 0)
    live_top3: list = field(default_factory=list)
    model_ms: float = 0.0

    def _motion(self, pts):
        hands = pts[L.HANDS, :2]
        present = np.isfinite(hands).all(-1)
        if not present.any():
            self.prev_hands = None
            return False, 0.0
        motion = 0.0
        if self.prev_hands is not None:
            both = present & np.isfinite(self.prev_hands).all(-1)
            if both.any():
                motion = float(np.linalg.norm(hands[both] - self.prev_hands[both], axis=-1).mean())
        self.prev_hands = hands
        return True, motion

    def _run(self, upto: int | None = None) -> np.ndarray:
        frames, times = self.frames[:upto], self.times[:upto]
        t0 = time.perf_counter()
        p = self.recognizer.probs(resample_to_fps(frames, times, self.fps))
        self.model_ms = (time.perf_counter() - t0) * 1000
        return p

    def _reset(self):
        self.active, self.frames, self.times = False, [], []
        self.committed, self.streak, self.live_top3 = False, (None, 0), []
        self.n_hand = 0

    def force(self, frames, times) -> Event | None:
        """Classify an explicit segment (push-to-sign mode)."""
        if len(frames) < 2:
            return None
        self.frames, self.times = list(frames), list(times)
        t0 = time.perf_counter()
        p = self._run()
        top3 = self.recognizer.top(p)
        self._reset()
        word = top3[0][0] if top3[0][1] >= self.threshold else None
        return Event(word, top3, False, (time.perf_counter() - t0) * 1000)

    def _start(self, t: float) -> None:
        self._reset()
        self.active, self.last_motion_t, self.last_hand_t = True, t, t
        pre = []
        for pts, tp, hand in reversed(self.recent):  # contiguous frames with hands, newest first
            if not hand or t - tp > self.pre_roll_s:
                break
            pre.append((pts, tp))
        for pts, tp in reversed(pre):
            self.frames.append(pts)
            self.times.append(tp)
            self.n_hand += 1

    def push(self, pts: np.ndarray, t: float) -> Event | None:
        """t: the frame's time in seconds (stream clock). Latencies use the wall clock."""
        wall0 = time.perf_counter()
        has_hand, motion = self._motion(pts)
        moving = has_hand and motion > self.motion_thresh
        if not self.active:
            if moving:
                self._start(t)
            else:
                self.recent.append((pts, t, has_hand))
                return None
        self.frames.append(pts)
        self.times.append(t)
        if has_hand:
            self.last_hand_t = t
            self.n_hand += 1
        if moving:
            self.last_motion_t = t

        n = len(self.frames)
        gone = (t - self.last_hand_t) >= self.gone_s
        held = has_hand and (t - self.last_motion_t) >= self.hold_s
        if gone or held or (t - self.times[0]) >= self.max_s:
            end_t = self.last_motion_t if (held or self.trim_still) else self.last_hand_t
            keep = max(1, int(np.searchsorted(np.asarray(self.times), end_t, side="right")))
            event = None
            if not self.committed and self.n_hand >= self.min_frames:
                p = self._run(keep)
                top3 = self.recognizer.top(p)
                word = top3[0][0] if top3[0][1] >= self.threshold else None
                # decision latency = the wait for the end condition + compute on this frame
                wait_ms = (t - end_t) * 1000
                event = Event(word, top3, False, wait_ms + (time.perf_counter() - wall0) * 1000)
            self._reset()
            self.recent.clear()
            return event

        if self.committed or not has_hand or self.n_hand < self.min_frames or n % self.every:
            return None
        p = self._run()
        self.live_top3 = self.recognizer.top(p)
        name, conf = self.live_top3[0]
        if conf >= self.early_conf:
            same = self.streak[0] == name
            self.streak = (name, self.streak[1] + 1 if same else 1)
            if self.streak[1] >= self.stable:
                self.committed = True
                return Event(name, self.live_top3, True, (time.perf_counter() - wall0) * 1000)
        else:
            self.streak = (None, 0)
        return None


# ----------------------------------------------------------------------------- speech + text

class Speaker(threading.Thread):
    """Speaks on a background thread so video never stalls."""

    def __init__(self, engine: str, lang: str):
        super().__init__(daemon=True)
        self.engine, self.lang, self.q = engine, lang, queue.Queue()

    def say(self, text: str) -> None:
        if self.engine != "none" and text:
            self.q.put(text)

    def run(self) -> None:
        try:
            if self.engine == "pyttsx3":
                import pyttsx3
                tts = pyttsx3.init()
                while True:
                    tts.say(self.q.get())
                    tts.runAndWait()
            elif self.engine == "say":  # macOS built-in, no extra package
                import subprocess
                while True:
                    subprocess.run(["say", self.q.get()])
            elif self.engine == "gtts":
                import subprocess
                import tempfile

                from gtts import gTTS
                while True:
                    text = self.q.get()
                    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                        path = f.name
                    gTTS(text, lang=self.lang).save(path)
                    subprocess.run(["afplay", path] if sys.platform == "darwin" else ["mpg123", "-q", path])
        except Exception as e:  # missing package / no audio: keep the demo running
            print(f"speech disabled: {e}")


def put_text(img, text, org, scale=1.0, color=(255, 255, 255), thick=2):
    import cv2

    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class Stats:
    def __init__(self, n=120):
        self.d = {}
        self.n = n

    def add(self, key, ms):
        self.d.setdefault(key, deque(maxlen=self.n)).append(ms)

    def med(self, key):
        v = self.d.get(key)
        return float(np.median(v)) if v else 0.0

    def report(self):
        return {k: {"p50": round(float(np.median(v)), 2), "p95": round(float(np.percentile(v, 95)), 2)}
                for k, v in self.d.items()}


# ----------------------------------------------------------------------------- main loop

def main() -> None:
    import cv2

    from src.tracker import HolisticTracker, draw_skeleton

    default_tts = "say" if sys.platform == "darwin" else "pyttsx3"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=ROOT / "app" / "model.onnx")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None, help="video file instead of the webcam")
    ap.add_argument("--track-width", type=int, default=640, help="frame width given to MediaPipe")
    ap.add_argument("--threshold", type=float, default=0.6, help="min confidence to show a word")
    ap.add_argument("--early-conf", type=float, default=0.8, help="confidence for an early commit")
    ap.add_argument("--stable", type=int, default=3, help="identical confident runs for an early commit")
    ap.add_argument("--every", type=int, default=2, help="run the model every N frames during a sign")
    ap.add_argument("--gone", type=float, default=0.4, help="seconds without hands that end a sign")
    ap.add_argument("--hold", type=float, default=0.6, help="seconds of still, visible hands that end a sign")
    ap.add_argument("--tts", choices=["say", "pyttsx3", "gtts", "none"], default=default_tts)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--benchmark", type=int, default=0, help="process N frames, print latency stats, exit")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    rec = Recognizer(args.model)
    engine = SignEngine(rec, threshold=args.threshold, early_conf=args.early_conf, stable=args.stable,
                        every=args.every, gone_s=args.gone, hold_s=args.hold)
    tracker = HolisticTracker()
    source = VideoFile(args.video) if args.video else Camera(args.camera)
    speaker = Speaker("none" if args.benchmark else args.tts, args.lang)
    speaker.start()
    stats = Stats(n=10**6 if args.benchmark else 120)

    caption, caption_info, sentence = "", "", deque(maxlen=10)
    push_mode, pushing, push_buf = False, False, ([], [])
    debug, frames_done, t_start = True, 0, time.perf_counter()
    last_pts = np.full((L.N_POINTS, 3), np.nan, np.float32)

    def emit(ev: Event | None):
        nonlocal caption, caption_info
        if ev is None:
            return
        caption = ev.word or "?"
        caption_info = f"{ev.top3[0][1]:.0%} {'early' if ev.early else 'end'} +{ev.decision_ms:.0f} ms"
        stats.add("decision_ms_early" if ev.early else "decision_ms_end", ev.decision_ms)
        if ev.word:
            sentence.append(ev.word)
            speaker.say(ev.word)
        if args.benchmark or args.no_window:
            print(f"word={caption!r} conf={ev.top3[0][1]:.2f} {caption_info}")

    try:
        while True:
            frame, t_cap = source.read()
            if frame is None:
                if not source.running:
                    break
                continue
            t0 = time.perf_counter()
            h, w = frame.shape[:2]
            small = frame if w <= args.track_width else cv2.resize(
                frame, (args.track_width, int(h * args.track_width / w)), interpolation=cv2.INTER_AREA)
            _, pts = tracker.process(small)  # un-mirrored, like the ISLR recordings
            t1 = time.perf_counter()
            last_pts = pts
            t_stream = (source.n / source.fps) if args.video else t_cap
            if push_mode:
                if pushing:
                    push_buf[0].append(pts)
                    push_buf[1].append(t_stream)
            else:
                emit(engine.push(pts, t_stream))
            t2 = time.perf_counter()

            stats.add("frame_age_ms", (t0 - t_cap) * 1000)
            stats.add("tracking_ms", (t1 - t0) * 1000)
            stats.add("engine_ms", (t2 - t1) * 1000)
            stats.add("capture_to_result_ms", (t2 - t_cap) * 1000)
            frames_done += 1

            if not args.no_window:
                view = cv2.flip(frame, 1)
                if debug:
                    draw_skeleton(view, last_pts, mirrored=True)
                vh, vw = view.shape[:2]
                cv2.rectangle(view, (0, vh - 100), (vw, vh), (0, 0, 0), -1)
                put_text(view, caption, (20, vh - 50), 1.6, (255, 255, 255), 3)
                put_text(view, caption_info, (vw - 260, vh - 55), 0.55, (160, 160, 160), 1)
                put_text(view, " ".join(sentence), (20, vh - 15), 0.7, (200, 200, 200), 1)
                if debug:
                    fps = frames_done / max(time.perf_counter() - t_start, 1e-6)
                    mode = ("PUSH " + ("REC" if pushing else "ready")) if push_mode else \
                        ("signing" if engine.active else "waiting")
                    put_text(view, f"{mode} | {fps:4.1f} fps | track {stats.med('tracking_ms'):.0f} ms | "
                                   f"model {engine.model_ms:.1f} ms | latency {stats.med('capture_to_result_ms'):.0f} ms",
                             (10, 24), 0.5, (120, 255, 120), 1)
                    for i, (name, p) in enumerate(engine.live_top3):
                        put_text(view, f"{p:4.0%} {name}", (10, 52 + 24 * i), 0.6)
                cv2.imshow("sign2text", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    sentence.clear()
                    caption = caption_info = ""
                elif key == ord("s"):
                    speaker.say(" ".join(sentence))
                elif key == ord("d"):
                    debug = not debug
                elif key == ord("p"):
                    push_mode, pushing, push_buf = not push_mode, False, ([], [])
                elif key == ord(" "):
                    push_mode = True
                    if pushing:
                        emit(engine.force(*push_buf))
                    pushing, push_buf = not pushing, ([], [])

            if args.benchmark and frames_done >= args.benchmark:
                break
    finally:
        source.close()
        tracker.close()
        if not args.no_window:
            cv2.destroyAllWindows()

    if args.benchmark or args.no_window:
        elapsed = time.perf_counter() - t_start
        print(json.dumps({"frames": frames_done, "fps": round(frames_done / elapsed, 1),
                          "dropped_frames": source.dropped, "ms": stats.report()}, indent=2))


if __name__ == "__main__":
    main()

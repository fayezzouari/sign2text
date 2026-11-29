"""Live demo: webcam -> MediaPipe Holistic -> ONNX transformer -> caption + speech.

    python app/live.py --model app/model.onnx
    python app/live.py --model app/model.onnx --tts gtts --lang ar --font /path/to/arabic.ttf

Keys: q quit · c clear sentence · s speak the sentence · d toggle debug panel
      p toggle push-to-sign mode (fallback when automatic segmentation is unreliable)
      space in push-to-sign mode: press once to start a sign, again to end it
            (pressing space in automatic mode switches to push-to-sign)
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import landmarks as L  # noqa: E402
from src.preprocess import preprocess_clip, to_features  # noqa: E402


# ----------------------------------------------------------------------------- segmentation

class Segmenter:
    """Cuts the frame stream into single signs.

    A sign starts when a hand is visible and moving; it ends after `still_s`
    seconds of stillness or no hands. Segments shorter than `min_frames` are
    discarded, and segments longer than `max_frames` are closed early.
    """

    def __init__(self, fps: float = 30, still_s: float = 0.5, motion_thresh: float = 0.004,
                 min_frames: int = 8, max_frames: int = 120):
        self.still_frames = max(1, int(still_s * fps))
        self.motion_thresh = motion_thresh
        self.min_frames, self.max_frames = min_frames, max_frames
        self.frames: list[np.ndarray] = []
        self.active = False
        self.quiet = 0
        self.prev_hands: np.ndarray | None = None

    def _motion(self, pts: np.ndarray) -> tuple[bool, float]:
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

    def push(self, pts: np.ndarray) -> np.ndarray | None:
        """Add one frame ([P, 3]); returns a finished segment [T, P, 3] or None."""
        has_hand, motion = self._motion(pts)
        moving = has_hand and motion > self.motion_thresh
        if not self.active:
            if moving:
                self.active, self.quiet, self.frames = True, 0, [pts]
            return None
        self.frames.append(pts)
        self.quiet = 0 if moving else self.quiet + 1
        if self.quiet >= self.still_frames or len(self.frames) >= self.max_frames:
            seg = self.frames[: len(self.frames) - self.quiet] if self.quiet else self.frames
            self.active, self.frames, self.quiet = False, [], 0
            if len(seg) >= self.min_frames:
                return np.stack(seg)
        return None


# ----------------------------------------------------------------------------- model

class Recognizer:
    def __init__(self, model_path: Path, threshold: float):
        import onnxruntime as ort

        meta = json.loads(model_path.with_suffix(".json").read_text())
        self.names = meta["label_names"]
        self.point_idx = np.array(meta["point_idx"])
        self.num_frames = meta["num_frames"]
        self.threshold = threshold
        self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def __call__(self, segment: np.ndarray):
        clip, length = preprocess_clip(segment, self.num_frames)
        x = to_features(clip, self.point_idx)[None].astype(np.float32)
        mask = (np.arange(self.num_frames) < max(length, 1))[None]
        t0 = time.perf_counter()
        logits = self.sess.run(None, {"x": x, "mask": mask})[0][0]
        ms = (time.perf_counter() - t0) * 1000
        p = np.exp(logits - logits.max())
        p /= p.sum()
        top = np.argsort(-p)[:3]
        top3 = [(self.names[i], float(p[i])) for i in top]
        word = top3[0][0] if top3[0][1] >= self.threshold else None
        return word, top3, ms


# ----------------------------------------------------------------------------- speech

class Speaker(threading.Thread):
    """Speaks words on a background thread so the video never stalls."""

    def __init__(self, engine: str, lang: str):
        super().__init__(daemon=True)
        self.engine, self.lang, self.q = engine, lang, queue.Queue()

    def say(self, text: str) -> None:
        if self.engine != "none" and text:
            self.q.put(text)

    def run(self) -> None:
        if self.engine == "pyttsx3":
            import pyttsx3
            tts = pyttsx3.init()
            while True:
                tts.say(self.q.get())
                tts.runAndWait()
        elif self.engine == "gtts":  # needs internet; supports Arabic
            import subprocess
            import tempfile

            from gtts import gTTS
            while True:
                text = self.q.get()
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                    path = f.name
                try:
                    gTTS(text, lang=self.lang).save(path)
                    if sys.platform == "darwin":
                        subprocess.run(["afplay", path])
                    else:  # Linux: mpg123; Windows: pip install playsound
                        try:
                            from playsound import playsound
                            playsound(path)
                        except ImportError:
                            subprocess.run(["mpg123", "-q", path])
                except Exception as e:  # no internet, no player: keep the demo running
                    print(f"tts failed: {e}")


# ----------------------------------------------------------------------------- drawing

class TextDrawer:
    """OpenCV can't draw Arabic; use Pillow with a TTF font when one is given."""

    def __init__(self, font_path: str | None):
        self.font_path = font_path
        self._fonts = {}

    def put(self, img, text, org, size=32, color=(255, 255, 255)):
        import cv2

        ascii_only = all(ord(ch) < 128 for ch in text)
        if ascii_only or not self.font_path:
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size / 32, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size / 32, color, 2, cv2.LINE_AA)
            return
        from PIL import Image, ImageDraw, ImageFont
        try:
            import arabic_reshaper
            from bidi.algorithm import get_display
            text = get_display(arabic_reshaper.reshape(text))
        except ImportError:
            pass
        font = self._fonts.setdefault(size, ImageFont.truetype(self.font_path, size))
        pil = Image.fromarray(img[:, :, ::-1])
        ImageDraw.Draw(pil).text((org[0], org[1] - size), text, font=font, fill=color[::-1],
                                 stroke_width=3, stroke_fill=(0, 0, 0))
        img[:] = np.asarray(pil)[:, :, ::-1]


def main() -> None:
    import cv2

    from src.tracker import HolisticTracker, draw_skeleton

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=Path(__file__).parent / "model.onnx")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--tts", choices=["pyttsx3", "gtts", "none"], default="pyttsx3")
    ap.add_argument("--lang", default="en", help="gTTS language, e.g. ar or fr")
    ap.add_argument("--font", default=None, help="TTF font for non-Latin labels (e.g. Arabic)")
    ap.add_argument("--still", type=float, default=0.5, help="seconds of stillness that end a sign")
    args = ap.parse_args()

    rec = Recognizer(args.model, args.threshold)
    tracker = HolisticTracker()
    speaker = Speaker(args.tts, args.lang)
    speaker.start()
    draw = TextDrawer(args.font)
    cap = cv2.VideoCapture(args.camera)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    seg = Segmenter(fps=fps if 5 < fps < 120 else 30, still_s=args.still)

    caption, top3, latency = "", [], 0.0
    sentence: deque[str] = deque(maxlen=12)
    push_mode, pushing, push_frames, debug = False, False, [], True
    fps_t, fps_n, fps_shown = time.time(), 0, 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        _, pts = tracker.process(frame)  # MediaPipe sees the un-mirrored frame, like ISLR
        segment = None
        if push_mode:
            if pushing:
                push_frames.append(pts)
        else:
            segment = seg.push(pts)

        if segment is not None:
            word, top3, latency = rec(segment)
            caption = word or "?"
            if word:
                sentence.append(word)
                speaker.say(word)

        view = cv2.flip(frame, 1)  # selfie view for the user only
        if debug:
            draw_skeleton(view, pts, mirrored=True)
        h, w = view.shape[:2]
        cv2.rectangle(view, (0, h - 110), (w, h), (0, 0, 0), -1)
        draw.put(view, caption, (20, h - 55), size=44)
        draw.put(view, " ".join(sentence), (20, h - 15), size=24, color=(200, 200, 200))

        fps_n += 1
        if time.time() - fps_t > 1:
            fps_shown, fps_t, fps_n = fps_n / (time.time() - fps_t), time.time(), 0
        if debug:
            status = "PUSH-TO-SIGN " + ("(recording)" if pushing else "(space to start)") if push_mode \
                else ("signing..." if seg.active else "waiting for a sign")
            draw.put(view, f"{status}  {fps_shown:.0f} fps  model {latency:.1f} ms", (10, 25), size=18,
                     color=(120, 255, 120))
            for i, (name, p) in enumerate(top3):
                draw.put(view, f"{p:4.0%}  {name}", (10, 55 + 24 * i), size=20)

        cv2.imshow("sign2text", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            sentence.clear()
            caption = ""
        if key == ord("s"):
            speaker.say(" ".join(sentence))
        if key == ord("d"):
            debug = not debug
        if key == ord("p"):
            push_mode, pushing, push_frames = not push_mode, False, []
        if key == ord(" "):
            if not push_mode:
                push_mode = True
            if pushing and len(push_frames) >= 4:
                word, top3, latency = rec(np.stack(push_frames))
                caption = word or "?"
                if word:
                    sentence.append(word)
                    speaker.say(word)
            pushing, push_frames = not pushing, []

    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

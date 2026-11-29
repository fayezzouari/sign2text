"""Webcam recorder for the Tunisian sign dataset. Saves keypoints only, never video.

    python tools/record.py --signer p01 --signs tools/signs.txt --reps 10 --out data/tunisian-signs

For each sign in the list, the window shows the sign name; press space to
record one repetition (a 3-2-1 countdown, then `--seconds` of capture), repeat
`--reps` times. Keys: space record · n skip to next sign · b redo the last clip · q quit.

Each clip is saved as <out>/<sign>/<signer>_<sign>_<rep>.npy with shape
[T, 89, 3] (the kept landmarks of src/landmarks.py, NaN when missing), and a row
(path, sign, signer, rep, frames) is appended to <out>/metadata.csv.
Zip the folder and upload it as a private Kaggle dataset `tunisian-signs`.

Get consent from every person before recording.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    import cv2

    from src.tracker import HolisticTracker, draw_skeleton

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", required=True, help="anonymous id, e.g. p01")
    ap.add_argument("--signs", type=Path, default=Path(__file__).parent / "signs.txt")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=2.5)
    ap.add_argument("--out", type=Path, default=Path("data/tunisian-signs"))
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    signs = [s.strip() for s in args.signs.read_text(encoding="utf-8").splitlines()
             if s.strip() and not s.startswith("#")]
    args.out.mkdir(parents=True, exist_ok=True)
    meta_path = args.out / "metadata.csv"
    new_file = not meta_path.exists()
    meta_f = meta_path.open("a", newline="", encoding="utf-8")
    writer = csv.writer(meta_f)
    if new_file:
        writer.writerow(["path", "sign", "signer", "rep", "frames"])

    tracker = HolisticTracker()
    cap = cv2.VideoCapture(args.camera)

    def show(text_lines, pts=None, color=(255, 255, 255)):
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("camera read failed")
        res_pts = tracker.process(frame)[1] if pts is None else pts
        view = cv2.flip(frame, 1)
        draw_skeleton(view, res_pts, mirrored=True)
        for i, line in enumerate(text_lines):
            cv2.putText(view, line, (15, 35 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
            cv2.putText(view, line, (15, 35 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.imshow("record", view)
        return frame, res_pts, cv2.waitKey(1) & 0xFF

    def existing_reps(sign):
        return len(list((args.out / sign).glob(f"{args.signer}_{sign}_*.npy")))

    last_saved: Path | None = None
    try:
        for sign in signs:
            (args.out / sign).mkdir(exist_ok=True)
            while (rep := existing_reps(sign)) < args.reps:
                _, _, key = show([f"sign: {sign}", f"rep {rep + 1}/{args.reps}  [space] record  [n] next  "
                                  "[b] redo last  [q] quit"])
                if key == ord("q"):
                    return
                if key == ord("n"):
                    break
                if key == ord("b") and last_saved and last_saved.exists():
                    last_saved.unlink()
                    print(f"deleted {last_saved} (metadata row is ignored when the file is missing)")
                    last_saved = None
                    continue
                if key != ord(" "):
                    continue
                t_end = time.time() + 3
                while time.time() < t_end:
                    show([f"sign: {sign}", f"get ready... {int(t_end - time.time()) + 1}"], color=(0, 200, 255))
                frames = []
                t_end = time.time() + args.seconds
                while time.time() < t_end:
                    _, pts, _ = show([f"RECORDING {sign}"], color=(0, 0, 255))
                    frames.append(pts)
                arr = np.stack(frames).astype(np.float32)
                hands_seen = np.isfinite(arr[:, :42]).any(axis=(1, 2)).mean()
                if hands_seen < 0.3:
                    print(f"  hands visible in only {hands_seen:.0%} of frames; not saved, try again")
                    continue
                path = args.out / sign / f"{args.signer}_{sign}_{rep:02d}.npy"
                np.save(path, arr)
                writer.writerow([path.relative_to(args.out).as_posix(), sign, args.signer, rep, len(arr)])
                meta_f.flush()
                last_saved = path
                print(f"saved {path} ({len(arr)} frames, hands in {hands_seen:.0%})")
    finally:
        meta_f.close()
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

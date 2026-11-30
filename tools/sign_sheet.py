"""Draw a "sign sheet": one row per ISLR clip with skeleton keyframes, the fingertip path
and the model's prediction.

    python tools/sign_sheet.py --root path/to/asl-signs --picks picks.txt --out docs/sheet.png

picks.txt: one "<sign> <path relative to root>" per line (paths as in train.csv).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import landmarks as L  # noqa: E402

HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
LEFT, RIGHT = "#2e7d32", "#c62828"


def full_array(df: pd.DataFrame) -> np.ndarray:
    frames = np.sort(df.frame.unique())
    pos = np.searchsorted(frames, df.frame.values)
    point = df.type.map(L.TYPE_OFFSET).values + df.landmark_index.values
    a = np.full((len(frames), L.N_HOLISTIC, 3), np.nan, np.float32)
    a[pos, point] = df[["x", "y", "z"]].values
    return a


def draw_frame(ax, f, alpha=1.0):
    face = f[:468]
    ax.scatter(face[:, 0], face[:, 1], s=0.15, c="#9e9e9e", alpha=0.5 * alpha)
    pose = f[L.POSE_OFFSET:L.POSE_OFFSET + 33]
    for i, j in POSE:
        if np.isfinite(pose[[i, j], 0]).all():
            ax.plot(pose[[i, j], 0], pose[[i, j], 1], c="#607d8b", lw=2, alpha=alpha)
    for off, c in ((L.LEFT_HAND_OFFSET, LEFT), (L.RIGHT_HAND_OFFSET, RIGHT)):
        hand = f[off:off + 21]
        if not np.isfinite(hand[:, 0]).any():
            continue
        for i, j in HAND:
            if np.isfinite(hand[[i, j], 0]).all():
                ax.plot(hand[[i, j], 0], hand[[i, j], 1], c=c, lw=1.3, alpha=alpha)
        ax.scatter(hand[:, 0], hand[:, 1], s=3, c=c, alpha=alpha)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from app.live import Recognizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--picks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=ROOT / "app" / "model.onnx")
    ap.add_argument("--keyframes", type=int, default=6)
    ap.add_argument("--title", default="ASL signs from held-out test signers (Google ISLR)")
    args = ap.parse_args()

    rec = Recognizer(args.model)
    picks = [line.split() for line in args.picks.read_text().splitlines() if line.strip()]
    k = args.keyframes
    fig, axes = plt.subplots(len(picks), k + 1, figsize=(2.0 * (k + 1), 2.25 * len(picks)), squeeze=False)
    n_right = 0
    for r, (sign, path) in enumerate(picks):
        a = full_array(pd.read_parquet(args.root / path))
        top = rec.top(rec.probs(a[:, L.HOLISTIC_KEEP]))
        hands = np.isfinite(a[:, L.LEFT_HAND_OFFSET:L.LEFT_HAND_OFFSET + 21, 0]).any(1) | \
            np.isfinite(a[:, L.RIGHT_HAND_OFFSET:L.RIGHT_HAND_OFFSET + 21, 0]).any(1)
        idx = np.flatnonzero(hands) if hands.sum() >= k else np.arange(len(a))
        sel = idx[np.round(np.linspace(0, len(idx) - 1, k)).astype(int)]

        upper = list(range(468)) + [L.POSE_OFFSET + i for i in L.POSE_KEEP] + \
            list(range(L.LEFT_HAND_OFFSET, L.LEFT_HAND_OFFSET + 21)) + \
            list(range(L.RIGHT_HAND_OFFSET, L.RIGHT_HAND_OFFSET + 21))
        visible = a[:, upper, :2].reshape(-1, 2)  # face, hands, upper body (not hips/legs)
        visible = visible[np.isfinite(visible).all(1)]
        (x0, y0), (x1, y1) = np.percentile(visible, 1, 0), np.percentile(visible, 99, 0)
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + 0.06

        for c, fi in enumerate(sel):
            draw_frame(axes[r, c], a[fi])
            axes[r, c].set_title(f"frame {fi + 1}/{len(a)}", fontsize=7, color="#555")
        ax = axes[r, k]
        draw_frame(ax, a[sel[len(sel) // 2]], alpha=0.25)
        for off, c in ((L.LEFT_HAND_OFFSET, LEFT), (L.RIGHT_HAND_OFFSET, RIGHT)):
            tip = a[:, off + 8, :2]
            ok = np.isfinite(tip).all(1)
            if ok.sum() > 1:
                ax.plot(tip[ok, 0], tip[ok, 1], c=c, lw=1.5)
                ax.scatter(tip[ok, 0][0], tip[ok, 1][0], facecolors="none", edgecolors=c, s=18)
                ax.scatter(tip[ok, 0][-1], tip[ok, 1][-1], c=c, s=12)
        ax.set_title("index-fingertip path", fontsize=7, color="#555")
        for ax in axes[r]:
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy + half, cy - half)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#ddd")
        right = top[0][0] == sign
        n_right += right
        axes[r, 0].set_ylabel(sign, fontsize=13, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)
        axes[r, 0].text(-0.08, 0.12, f"model: {top[0][0]} {top[0][1]:.0%}\n2nd: {top[1][0]} {top[1][1]:.0%}",
                        transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=7.5,
                        color=LEFT if right else RIGHT)
    fig.suptitle(f"{args.title}: model right on {n_right}/{len(picks)}\n"
                 "camera view: green = left hand, red = right hand. Keyframes span the frames with a visible hand; "
                 "last column traces the index fingertips (hollow = start, filled = end)", fontsize=10)
    fig.tight_layout(rect=(0.06, 0, 1, 0.975))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"saved {args.out} (model right on {n_right}/{len(picks)})")


if __name__ == "__main__":
    main()

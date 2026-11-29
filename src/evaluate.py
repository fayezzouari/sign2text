"""Metrics, confusion analysis, CPU latency and attention maps.

    python -m src.evaluate --ckpt runs/asl/best.pt --split test --out runs/asl/eval
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for x, mask, y in loader:
        logits.append(model(x.to(device), mask.to(device)).float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def topk_accuracy(logits: np.ndarray, labels: np.ndarray, k: int) -> float:
    k = min(k, logits.shape[1])
    topk = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    return float((topk == labels[:, None]).any(1).mean())


def macro_f1(pred: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = np.sum((pred == c) & (labels == c))
        fp = np.sum((pred == c) & (labels != c))
        fn = np.sum((pred != c) & (labels == c))
        if tp + fp + fn == 0:
            continue  # class absent from this split and never predicted
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def confusion_matrix(pred, labels, num_classes) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels, pred), 1)
    return cm


def most_confused(cm: np.ndarray, names: list[str], n: int = 15) -> list[dict]:
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(-off, axis=None)[:n]
    out = []
    for f in flat:
        t, p = np.unravel_index(f, off.shape)
        if off[t, p] == 0:
            break
        out.append({"true": names[t], "predicted": names[p], "count": int(off[t, p]),
                    "of_true": int(cm[t].sum())})
    return out


def compute_metrics(logits, labels, names) -> dict:
    pred = logits.argmax(1)
    cm = confusion_matrix(pred, labels, len(names))
    return {
        "n": int(len(labels)),
        "top1": float((pred == labels).mean()) if len(labels) else 0.0,
        "top5": topk_accuracy(logits, labels, 5) if len(labels) else 0.0,
        "macro_f1": macro_f1(pred, labels, len(names)),
        "most_confused": most_confused(cm, names),
    }, cm


@torch.no_grad()
def cpu_latency_ms(model, in_dim: int, num_frames: int = 64, runs: int = 100) -> float:
    """Median single-clip latency on CPU, batch size 1, in milliseconds."""
    import copy

    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, num_frames, in_dim)
    mask = torch.ones(1, num_frames, dtype=torch.bool)
    for _ in range(10):
        m(x, mask)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        m(x, mask)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def plot_confusion(cm: np.ndarray, names: list[str], path: Path, top: int = 30) -> None:
    """Confusion matrix restricted to the `top` classes with the most errors."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    errors = cm.sum(1) - np.diag(cm)
    idx = np.argsort(-errors)[:top]
    sub = cm[np.ix_(idx, idx)]
    norm = sub / np.maximum(cm[idx].sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(idx)), [names[i] for i in idx], rotation=90, fontsize=7)
    ax.set_yticks(range(len(idx)), [names[i] for i in idx], fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion (row-normalized), {len(idx)} most-confused signs")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_attention(model, dataset, names: list[str], path: Path, n: int = 6, seed: int = 0) -> None:
    """CLS-token attention over frames (last layer, mean over heads) for a few clips."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not hasattr(model, "set_store_attention"):
        return
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(dataset), size=min(n, len(dataset)), replace=False)
    model.eval().set_store_attention(True)
    device = next(model.parameters()).device
    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 1.6 * len(picks)), squeeze=False)
    for ax, i in zip(axes[:, 0], picks):
        x, mask, y = dataset[int(i)]
        logits = model(x[None].to(device), mask[None].to(device))
        att = model.attention_maps()[-1][0].mean(0)[0, 1:].float().cpu().numpy()  # CLS -> frames
        length = int(mask.sum())
        ax.bar(range(length), att[:length], color="#3b6fb6")
        pred = int(logits.argmax(1))
        ax.set_title(f"true: {names[y]}   predicted: {names[pred]}", fontsize=9)
        ax.set_xlim(-0.5, len(att) - 0.5)
        ax.set_yticks([])
    axes[-1, 0].set_xlabel("frame")
    model.set_store_attention(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    from torch.utils.data import DataLoader

    from .train import load_checkpoint_model, make_splits

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--data-root", default=None, help="override the cache path stored in the checkpoint")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint_model(args.ckpt, device)
    cfg = ckpt["cfg"]
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    datasets, _ = make_splits(cfg, augment=False)
    ds = datasets[args.split]
    names = ckpt["label_names"]
    loader = DataLoader(ds, batch_size=256, num_workers=2)
    logits, labels = predict(model, loader, device)
    metrics, cm = compute_metrics(logits, labels, names)
    metrics["cpu_latency_ms"] = cpu_latency_ms(model, ckpt["in_dim"])

    out = Path(args.out or Path(args.ckpt).parent / f"eval_{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    np.save(out / "confusion.npy", cm)
    try:
        plot_confusion(cm, names, out / "confusion.png")
        plot_attention(model, ds, names, out / "attention.png")
    except ImportError:
        print("matplotlib not installed; skipping plots")
    print(json.dumps({k: v for k, v in metrics.items() if k != "most_confused"}, indent=2))
    print("most confused:", *[f"  {m['true']} -> {m['predicted']} ({m['count']})"
                              for m in metrics["most_confused"][:10]], sep="\n")


if __name__ == "__main__":
    main()

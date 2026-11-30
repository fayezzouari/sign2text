"""Export a checkpoint to ONNX for the CPU app, and check it against PyTorch.

    python -m src.export_onnx --ckpt runs/tn/best.pt --out app/model.onnx

Writes model.onnx and model.json (label names, landmark groups, frame count),
which is everything app/live.py needs.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import landmarks as L
from .preprocess import NUM_FRAMES
from .train import load_checkpoint_model


def export(ckpt_path: str | Path, out_path: str | Path, opset: int = 17) -> Path:
    model, ckpt = load_checkpoint_model(ckpt_path, "cpu")
    num_frames = ckpt["cfg"]["model"].get("max_len", NUM_FRAMES)
    x = torch.randn(1, num_frames, ckpt["in_dim"])
    mask = torch.ones(1, num_frames, dtype=torch.bool)
    mask[0, num_frames // 2:] = False
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kwargs = dict(input_names=["x", "mask"], output_names=["logits"], opset_version=opset,
                  dynamic_axes={"x": {0: "batch"}, "mask": {0: "batch"}, "logits": {0: "batch"}})
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:  # TorchScript exporter: no extra dependencies
            torch.onnx.export(model, (x, mask), str(out_path), dynamo=False, **kwargs)
        except TypeError:  # older torch without the `dynamo` argument
            torch.onnx.export(model, (x, mask), str(out_path), **kwargs)
        except Exception as e:  # legacy exporter removed: use torch.export (needs onnxscript)
            print(f"legacy exporter failed ({e}); trying dynamo=True")
            kwargs.pop("dynamic_axes")
            torch.onnx.export(model, (x, mask), str(out_path), dynamo=True, **kwargs)

    groups = ckpt.get("groups", ckpt["cfg"]["data"].get("landmarks"))
    meta = {
        "label_names": ckpt["label_names"],
        "groups": groups,
        "point_idx": L.select_points(groups).tolist(),
        "motion_lags": list(ckpt["cfg"]["data"].get("motion_lags") or []),
        "num_frames": num_frames,
        "in_dim": ckpt["in_dim"],
        "source_checkpoint": str(ckpt_path),
        "git_commit": ckpt.get("git_commit"),
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    try:
        import onnxruntime as ort
    except ImportError:
        print(f"exported {out_path} (install onnxruntime to verify)")
        return out_path
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    feeds = {"x": x.numpy(), "mask": mask.numpy()}
    got = sess.run(None, feeds)[0]
    with torch.no_grad():
        want = model(x, mask).numpy()
    diff = float(np.abs(got - want).max())
    for _ in range(10):
        sess.run(None, feeds)
    t0 = time.perf_counter()
    for _ in range(100):
        sess.run(None, feeds)
    ms = (time.perf_counter() - t0) * 10
    print(f"exported {out_path}: max |onnx - torch| = {diff:.2e}, CPU latency {ms:.2f} ms/clip")
    if diff > 1e-3:
        raise RuntimeError(f"ONNX output differs from PyTorch by {diff}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="app/model.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    export(args.ckpt, args.out, args.opset)


if __name__ == "__main__":
    main()

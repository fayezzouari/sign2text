"""Training loop: AdamW + warmup/cosine, label smoothing, AMP, checkpoints, logging.

    python -m src.train --config configs/asl_transformer.yaml
    python -m src.train --config configs/asl_transformer.yaml --set model.name=lstm out_dir=runs/lstm
    python -m src.train --config configs/asl_transformer.yaml --resume   # continue from last.pt

`--set key.sub=value` overrides any config entry (values are parsed as YAML,
so `data.landmarks=[hands,lips]` and `augment.enabled=false` work).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from .augment import Augmenter
from .dataset import Cache, SignDataset, limit_clips_per_sign, signer_split, worker_init_fn
from .evaluate import compute_metrics, predict, topk_accuracy
from .models import build_model, count_parameters

REPO = Path(__file__).resolve().parent.parent


# ----------------------------------------------------------------------------- config

def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    base = cfg.pop("base", None)
    if base:  # simple inheritance: `base: other.yaml` relative to this file
        parent = load_config(Path(path).parent / base)
        cfg = _merge(parent, cfg)
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(value)
    return cfg


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return os.environ.get("GIT_COMMIT", "unknown")


# ----------------------------------------------------------------------------- data

def make_splits(cfg: dict, augment: bool = True):
    """Build train/val/test datasets from the config. Returns (datasets, info)."""
    d = cfg["data"]
    seed = cfg.get("seed", 42)
    cache = Cache.load(d["root"])
    labels = cache.labels

    keep_classes = np.arange(len(cache.label_names))
    if d.get("num_signs"):  # e.g. 50-sign subset for quick ablations
        keep_classes = keep_classes[: int(d["num_signs"])]
    label_map = {int(c): i for i, c in enumerate(keep_classes)}
    label_names = [cache.label_names[c] for c in keep_classes]
    in_subset = np.isin(labels, keep_classes)

    split = signer_split(cache.signers, d.get("n_val_signers", 2), d.get("n_test_signers", 2), seed,
                         d.get("val_signers"), d.get("test_signers"))
    idx = {k: split[k][in_subset[split[k]]] for k in ("train", "val", "test")}
    if d.get("max_clips_per_sign"):
        idx["train"] = limit_clips_per_sign(idx["train"], labels, int(d["max_clips_per_sign"]), seed)

    groups = d.get("landmarks", ["hands", "lips", "pose"])
    aug = Augmenter(cfg.get("augment"), seed) if augment else None
    lags = d.get("motion_lags") or []
    datasets = {
        "train": SignDataset(cache, idx["train"], groups, label_map, aug, lags),
        "val": SignDataset(cache, idx["val"], groups, label_map, motion_lags=lags),
        "test": SignDataset(cache, idx["test"], groups, label_map, motion_lags=lags),
    }
    info = {"label_names": label_names, "signers": split["signers"], "groups": groups,
            "sizes": {k: len(v) for k, v in idx.items()}}
    return datasets, info


# ----------------------------------------------------------------------------- model / ckpt

def load_checkpoint_model(path: str | Path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["cfg"]["model"], ckpt["in_dim"], len(ckpt["label_names"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


def init_from_pretrained(model: nn.Module, path: str | Path) -> list[str]:
    """Load every weight whose name and shape match (the new head is skipped)."""
    src = torch.load(path, map_location="cpu", weights_only=False)["model"]
    own = model.state_dict()
    loaded = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
    own.update(loaded)
    model.load_state_dict(own)
    skipped = sorted(set(own) - set(loaded))
    print(f"init_from: loaded {len(loaded)} tensors, kept fresh: {skipped}")
    return skipped


def head_parameters(model: nn.Module) -> set[str]:
    return {n for n, _ in model.named_parameters() if n.startswith("head.")}


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    heads = head_parameters(model)
    for n, p in model.named_parameters():
        p.requires_grad = trainable or n in heads


def make_scheduler(opt, warmup_steps: int, total_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


# ----------------------------------------------------------------------------- loop

class Logger:
    def __init__(self, out_dir: Path, cfg: dict, resume: bool):
        self.path = out_dir / "log.csv"
        self.fields = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_top1", "val_top5", "time_s"]
        if not (resume and self.path.exists()):
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(self.fields)
        self.wandb = None
        log_cfg = cfg.get("log", {})
        if log_cfg.get("wandb"):
            try:
                import wandb
                self.wandb = wandb.init(project=log_cfg.get("project", "sign2text"),
                                        name=log_cfg.get("run_name") or out_dir.name,
                                        config=cfg, resume="allow")
            except Exception as e:  # missing package or API key: keep the CSV only
                print(f"wandb disabled: {e}")

    def log(self, row: dict) -> None:
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow([row.get(k) for k in self.fields])
        if self.wandb:
            self.wandb.log(row, step=row["epoch"])

    def finish(self, summary: dict) -> None:
        if self.wandb:
            self.wandb.summary.update({k: v for k, v in summary.items() if not isinstance(v, (list, dict))})
            self.wandb.finish()


def evaluate_loss(model, loader, device, criterion, amp) -> dict:
    model.eval()
    total, n, logits_all, labels_all = 0.0, 0, [], []
    with torch.no_grad():
        for x, mask, y in loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x, mask)
            total += criterion(logits.float(), y).item() * len(y)
            n += len(y)
            logits_all.append(logits.float().cpu())
            labels_all.append(y.cpu())
    if n == 0:
        return {"val_loss": float("nan"), "val_top1": float("nan"), "val_top5": float("nan")}
    logits = torch.cat(logits_all).numpy()
    labels = torch.cat(labels_all).numpy()
    return {"val_loss": total / n, "val_top1": float((logits.argmax(1) == labels).mean()),
            "val_top5": topk_accuracy(logits, labels, 5)}


def train(cfg: dict, resume: bool = False) -> dict:
    seed_everything(cfg.get("seed", 42))
    t = cfg["train"]
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = bool(t.get("amp", True)) and device == "cuda"

    datasets, info = make_splits(cfg)
    in_dim = datasets["train"].feature_dim
    num_classes = len(info["label_names"])
    print(f"device={device} amp={amp} in_dim={in_dim} classes={num_classes} sizes={info['sizes']}")
    print(f"signers: {info['signers']}")

    nw = int(t.get("num_workers", 4))
    g = torch.Generator().manual_seed(cfg.get("seed", 42))
    train_loader = DataLoader(datasets["train"], batch_size=t["batch_size"], shuffle=True, drop_last=True
                              if len(datasets["train"]) > t["batch_size"] else False,
                              num_workers=nw, pin_memory=device == "cuda", worker_init_fn=worker_init_fn,
                              generator=g, persistent_workers=nw > 0)
    val_loader = DataLoader(datasets["val"], batch_size=2 * t["batch_size"], num_workers=nw,
                            pin_memory=device == "cuda")

    model = build_model(cfg["model"], in_dim, num_classes).to(device)
    n_params = count_parameters(model)
    print(f"model: {cfg['model'].get('name', 'transformer')}, {n_params / 1e6:.2f}M parameters")
    if t.get("init_from") and not resume:
        init_from_pretrained(model, t["init_from"])

    # no weight decay on norms, biases, [CLS] and positional tables
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "pos" in n or n == "cls" else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": t.get("weight_decay", 0.05)},
                             {"params": no_decay, "weight_decay": 0.0}], lr=t["lr"])
    steps_per_epoch = max(1, len(train_loader))
    sched = make_scheduler(opt, t.get("warmup_epochs", 5) * steps_per_epoch, t["epochs"] * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=t.get("label_smoothing", 0.1))

    start_epoch, best = 0, -1.0
    if resume and (out_dir / "last.pt").exists():
        ck = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed from epoch {ck['epoch']} (best val top-1 {best:.4f})")

    meta = {"cfg": cfg, "in_dim": in_dim, "label_names": info["label_names"], "groups": info["groups"],
            "signers": info["signers"], "git_commit": git_commit(), "num_params": n_params}
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    logger = Logger(out_dir, cfg, resume)
    freeze_epochs = int(t.get("freeze_epochs", 0))

    for epoch in range(start_epoch, t["epochs"]):
        set_backbone_trainable(model, epoch >= freeze_epochs)
        model.train()
        t0, total, correct, n = time.time(), 0.0, 0, 0
        for x, mask, y in train_loader:
            x, mask, y = x.to(device, non_blocking=True), mask.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x, mask)
                loss = criterion(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)

        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": total / max(n, 1),
               "train_acc": correct / max(n, 1), **evaluate_loss(model, val_loader, device, criterion, amp),
               "time_s": round(time.time() - t0, 1)}
        logger.log(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

        score = row["val_top1"] if not math.isnan(row["val_top1"]) else -row["train_loss"]
        state = {**meta, "model": model.state_dict(), "optimizer": opt.state_dict(),
                 "scheduler": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                 "best": max(best, score), "val": row}
        torch.save(state, out_dir / "last.pt")
        if score > best:
            best = score
            torch.save({**meta, "model": model.state_dict(), "epoch": epoch, "val": row}, out_dir / "best.pt")

    # final test on held-out signers with the best checkpoint
    best_model, _ = load_checkpoint_model(out_dir / "best.pt", device)
    results = {"best_val_top1": best, "num_params": n_params, "git_commit": meta["git_commit"]}
    for split in ("val", "test"):
        if len(datasets[split]):
            loader = DataLoader(datasets[split], batch_size=2 * t["batch_size"], num_workers=nw)
            logits, labels = predict(best_model, loader, device)
            metrics, _ = compute_metrics(logits, labels, info["label_names"])
            results[split] = metrics
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    summary = {f"{s}_{k}": results[s][k] for s in ("val", "test") if s in results for k in ("top1", "top5", "macro_f1")}
    print("final:", json.dumps(summary, indent=2))
    logger.finish(summary)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()

"""Upload the code to Kaggle and start the notebooks from the command line.

    export KAGGLE_CONFIG_DIR=~/.kaggle_qcm          # folder holding kaggle.json
    python tools/kaggle_push.py code                 # zip git HEAD -> private dataset <user>/sign2text-src
    python tools/kaggle_push.py run 01               # push + run notebooks/01_preprocess.ipynb
    python tools/kaggle_push.py run 02               # needs 01's output
    python tools/kaggle_push.py status 02
    python tools/kaggle_push.py output 02 --to runs/kaggle

Kernels are private. 02 reads 01's output and 03 reads 02's output, through `kernel_sources`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NOTEBOOKS = {
    "01": ("01_preprocess", "sign2text-01-preprocess", False, ["asl-signs"], [], []),
    "02": ("02_train_asl", "sign2text-02-train-asl", True, [], ["sign2text-01-preprocess"], []),
    "03": ("03_finetune_tn", "sign2text-03-finetune-tn", True, [], ["sign2text-02-train-asl"],
           ["tunisian-signs"]),
    "04": ("04_ablations", "sign2text-04-ablations", True, [], ["sign2text-01-preprocess"], []),
    "05": ("05_motion", "sign2text-05-motion", True, [], ["sign2text-01-preprocess"], []),
    "06": ("06_fast", "sign2text-06-fast", True, [], ["sign2text-01-preprocess"], []),
}


def kaggle_user() -> str:
    cfg = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    return json.loads(cfg.read_text())["username"]


def sh(*args: str) -> str:
    print("$", " ".join(args))
    out = subprocess.run(args, capture_output=True, text=True)
    text = (out.stdout + out.stderr).strip()
    print(text)
    if out.returncode:
        raise SystemExit(out.returncode)
    return text


def push_code() -> None:
    user = kaggle_user()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "src_tree"
        src.mkdir()
        archive = subprocess.run(["git", "archive", "HEAD"], cwd=REPO, capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(src)], input=archive, check=True)
        (src / "COMMIT").write_text(commit + "\n")
        up = tmp / "upload"
        up.mkdir()
        shutil.make_archive(str(up / "sign2text-src"), "zip", src)
        meta = {"title": "sign2text-src", "id": f"{user}/sign2text-src", "licenses": [{"name": "other"}]}
        (up / "dataset-metadata.json").write_text(json.dumps(meta))
        exists = subprocess.run(["kaggle", "datasets", "status", f"{user}/sign2text-src"],
                                capture_output=True, text=True).returncode == 0
        if exists:
            sh("kaggle", "datasets", "version", "-p", str(up), "-m", f"commit {commit[:8]}")
        else:
            sh("kaggle", "datasets", "create", "-p", str(up))  # private by default
    print(f"code at commit {commit[:8]} -> {user}/sign2text-src")


def run(key: str) -> None:
    user = kaggle_user()
    nb, slug, gpu, comps, kernels, datasets = NOTEBOOKS[key]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(REPO / "notebooks" / f"{nb}.ipynb", tmp / f"{nb}.ipynb")
        meta = {
            "id": f"{user}/{slug}",
            "title": slug,
            "code_file": f"{nb}.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": gpu,
            "enable_internet": True,
            "competition_sources": comps,
            "kernel_sources": [f"{user}/{k}" for k in kernels],
            "dataset_sources": [f"{user}/sign2text-src"] + [f"{user}/{d}" for d in datasets],
        }
        if gpu:
            meta["machine_shape"] = "NvidiaTeslaP100"
        (tmp / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
        sh("kaggle", "kernels", "push", "-p", str(tmp))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["code", "run", "status", "output"])
    ap.add_argument("notebook", nargs="?", choices=list(NOTEBOOKS))
    ap.add_argument("--to", default="runs/kaggle")
    args = ap.parse_args()
    if args.action == "code":
        return push_code()
    if not args.notebook:
        ap.error("which notebook? 01, 02 or 03")
    ref = f"{kaggle_user()}/{NOTEBOOKS[args.notebook][1]}"
    if args.action == "run":
        run(args.notebook)
    elif args.action == "status":
        sh("kaggle", "kernels", "status", ref)
    else:
        sh("kaggle", "kernels", "output", ref, "-p", args.to)


if __name__ == "__main__":
    main()

"""Generates the three Kaggle notebooks (run once after editing the cells below).

    python notebooks/make_notebooks.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent

SETUP = '''# Get the code: the private Kaggle dataset "sign2text-src" (uploaded by tools/kaggle_upload.sh),
# or a clone from GitHub (needs Internet on; a private repo also needs a token).
import glob, os, shutil, subprocess, zipfile
REPO_URL = "https://github.com/fayezzouari/sign2text.git"
W = "/kaggle/working/sign2text"
if not os.path.exists(W):
    hits = glob.glob("/kaggle/input/**/src/train.py", recursive=True)
    archives = glob.glob("/kaggle/input/**/sign2text-src*.zip", recursive=True)
    if hits:
        shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), W)
    elif archives:
        zipfile.ZipFile(archives[0]).extractall(W)
    else:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, W], check=True)
os.chdir(W)
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
if not commit and os.path.exists("COMMIT"):
    commit = open("COMMIT").read().strip()
os.environ["GIT_COMMIT"] = commit or "unknown"
print("code at", W, "commit:", os.environ["GIT_COMMIT"])'''

WANDB = '''# Optional: Weights & Biases (Add-ons -> Secrets -> WANDB_API_KEY), then add log.wandb=true to --set
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
except Exception as e:
    print("no W&B key, logging to CSV only:", e)'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def notebook(cells, gpu):
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "gpu" if gpu else "none", "isInternetEnabled": True}}
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


NB1 = [
    md("""
# 01 · Preprocess Google ISLR
Input: the competition data **Google – Isolated Sign Language Recognition** (`asl-signs`, accept the rules first).
Output: `/kaggle/working/islr-processed` (X.npy, lengths.npy, labels.npy, signers.npy, meta.json).

After **Save Version → Save & Run All**, open the version's Output tab → **New Dataset** → name it `islr-processed`.
CPU is enough here; it takes about 15–30 minutes for 94k clips.
"""),
    code(SETUP),
    code('''ROOT = os.path.dirname(sorted(glob.glob("/kaggle/input/**/sign_to_prediction_index_map.json", recursive=True))[0])
print("competition data:", ROOT)
!python -m src.preprocess islr --root {ROOT} --out /kaggle/working/islr-processed --limit 500'''),
    md("Quick check on 500 clips above. When it looks right, run the full set:"),
    code("!python -m src.preprocess islr --root {ROOT} --out /kaggle/working/islr-processed"),
    code('''import json, numpy as np
X = np.load("/kaggle/working/islr-processed/X.npy", mmap_mode="r")
lengths = np.load("/kaggle/working/islr-processed/lengths.npy")
meta = json.load(open("/kaggle/working/islr-processed/meta.json"))
print(X.shape, X.dtype, "signs:", len(meta["label_names"]), "median length:", np.median(lengths))
# keep the output small: remove the cloned repo from /kaggle/working
!rm -rf /kaggle/working/sign2text'''),
]

NB2 = [
    md("""
# 02 · Train on ASL (from-scratch transformer)
Attach: the `islr-processed` dataset. Accelerator: **GPU** (P100 or T4). Use **Save & Run All (Commit)** for long runs:
the run continues after you close the browser, and `/kaggle/working` is kept as output.
If a session times out, re-run with `--resume` (attach this notebook's previous output and copy `last.pt` back first).
"""),
    code(SETUP),
    code(WANDB),
    code('''DATA = os.path.dirname(sorted(glob.glob("/kaggle/input/**/islr-processed/meta.json", recursive=True))[0])
print("data:", DATA)
OUT = "/kaggle/working/runs"
!nvidia-smi --query-gpu=name,memory.total --format=csv'''),
    md("## Main run: transformer, all landmarks, 80 epochs"),
    code('!python -m src.train --config configs/asl_transformer.yaml --set data.root={DATA} out_dir={OUT}/asl_transformer'),
    code('!python -m src.evaluate --ckpt {OUT}/asl_transformer/best.pt --split test'),
    code('!python -m src.export_onnx --ckpt {OUT}/asl_transformer/best.pt --out {OUT}/asl_transformer/model.onnx'),
    md("""
## Ablations (experiments 1–5)
Run these in separate commits to stay inside the session limit. `data.num_signs=50 train.epochs=40`
runs on a 50-sign subset when the quota is tight; compare runs only within the same setting.
"""),
    code('''FAST = "data.num_signs=50 train.epochs=40"   # set to "" for full runs
runs = {
    # 1. architecture
    "exp1_lstm":        "model.name=lstm",
    "exp1_cnn1d":       "model.name=cnn1d",
    "exp1_transformer": "",
    # 2. landmark sets
    "exp2_hands":       "data.landmarks=[hands]",
    "exp2_hands_lips":  "data.landmarks=[hands,lips]",
    # 3. augmentation
    "exp3_no_aug":      "augment.enabled=false",
    "exp3_no_mirror":   "augment.mirror=0",
    "exp3_no_affine":   "augment.affine=0",
    "exp3_no_speed":    "augment.speed=0",
    "exp3_no_framedrop":"augment.frame_drop=0",
    "exp3_no_lmdrop":   "augment.landmark_dropout=0",
    # 4. size
    "exp4_L2":          "model.num_layers=2",
    "exp4_L6":          "model.num_layers=6",
    "exp4_d128":        "model.d_model=128",
    "exp4_d256":        "model.d_model=256",
    # 5. positional encoding
    "exp5_learned_pe":  "model.pos_encoding=learned",
}
SELECT = []   # <- pick the runs for this commit, e.g. ["exp1_lstm", "exp1_cnn1d", "exp1_transformer"]
for name in SELECT:
    print("=" * 20, name)
    !python -m src.train --config configs/asl_transformer.yaml --set data.root={DATA} out_dir={OUT}/{name} {FAST} {runs[name]}'''),
    code('''# Summary table of every finished run
import json, glob, pandas as pd
rows = []
for f in sorted(glob.glob(f"{OUT}/*/results.json")):
    r = json.load(open(f))
    rows.append({"run": f.split("/")[-2], "params_M": r["num_params"] / 1e6,
                 **{f"{s}_{k}": r.get(s, {}).get(k) for s in ("val", "test") for k in ("top1", "top5", "macro_f1")}})
pd.DataFrame(rows).round(4)'''),
    code('!rm -rf /kaggle/working/sign2text'),
]

NB3 = [
    md("""
# 03 · Fine-tune on Tunisian signs
Attach: your private `tunisian-signs` dataset (folder from `tools/record.py`) and the **output of notebook 02**
(it contains `runs/asl_transformer/best.pt`). Accelerator: GPU (CPU also works; the set is small).
"""),
    code(SETUP),
    code(WANDB),
    code('''import glob
TN_RAW = os.path.dirname(sorted(glob.glob("/kaggle/input/**/tunisian-signs*/**/metadata.csv", recursive=True) + glob.glob("/kaggle/input/**/metadata.csv", recursive=True))[0])
ASL_CKPT = sorted(glob.glob("/kaggle/input/**/asl_transformer/best.pt", recursive=True))[0]
TN = "/kaggle/working/tn-processed"
OUT = "/kaggle/working/runs"
print("ASL weights:", ASL_CKPT)
!python -m src.preprocess tunisian --root {TN_RAW} --out {TN}'''),
    code('''import numpy as np
signers = sorted(set(np.load(f"{TN}/signers.npy").tolist()))
print("signers:", signers)
TEST = signers[-1]   # one person held out entirely; keep it fixed for every run below
COMMON = f"data.root={TN} data.test_signers=[{TEST}]"'''),
    md("## Main run: ASL-pretrained, head only for 5 epochs, then everything"),
    code('!python -m src.train --config configs/tn_finetune.yaml --set {COMMON} out_dir={OUT}/tn_finetune train.init_from={ASL_CKPT}'),
    code('!python -m src.evaluate --ckpt {OUT}/tn_finetune/best.pt --split test'),
    code('!python -m src.export_onnx --ckpt {OUT}/tn_finetune/best.pt --out {OUT}/tn_finetune/model.onnx'),
    md("""
## Experiment 6: from scratch vs ASL-pretrained, with 2 / 5 / 10 clips per sign
From-scratch runs train longer and without freezing.
"""),
    code('''for k in [2, 5, 10]:
    !python -m src.train --config configs/tn_finetune.yaml --set {COMMON} out_dir={OUT}/exp6_pre_k{k} train.init_from={ASL_CKPT} data.max_clips_per_sign={k}
    !python -m src.train --config configs/tn_finetune.yaml --set {COMMON} out_dir={OUT}/exp6_scratch_k{k} train.init_from=null train.freeze_epochs=0 train.lr=1e-3 train.epochs=80 data.max_clips_per_sign={k}'''),
    code('''import json, glob, pandas as pd
rows = []
for f in sorted(glob.glob(f"{OUT}/exp6_*/results.json")):
    name = f.split("/")[-2]
    r = json.load(open(f))
    rows.append({"init": "ASL-pretrained" if "_pre_" in name else "scratch",
                 "clips_per_sign": int(name.split("_k")[-1]), "test_top1": r["test"]["top1"],
                 "test_macro_f1": r["test"]["macro_f1"]})
df = pd.DataFrame(rows).sort_values(["init", "clips_per_sign"])
print(df.to_string(index=False))
ax = df.pivot(index="clips_per_sign", columns="init", values="test_top1").plot(marker="o", ylim=(0, 1))
ax.set_ylabel("top-1 accuracy, held-out signer"); ax.set_xlabel("training clips per sign")
ax.figure.savefig(f"{OUT}/exp6.png", dpi=150)'''),
    code('!rm -rf /kaggle/working/sign2text'),
]

NB4 = [
    md("""
# 04 · Ablations on a 50-sign subset (40 epochs each)
Attach: the output of notebook 01. Accelerator: GPU. Every run uses the same signer split and seed.
"""),
    code(SETUP),
    code('''DATA = os.path.dirname(sorted(glob.glob("/kaggle/input/**/islr-processed/meta.json", recursive=True))[0])
OUT = "/kaggle/working/ablations"
FAST = "data.num_signs=50 train.epochs=40"
runs = {
    "transformer (base)":   "",
    "lstm":                 "model.name=lstm",
    "cnn1d":                "model.name=cnn1d",
    "hands only":           "data.landmarks=[hands]",
    "hands + lips":         "data.landmarks=[hands,lips]",
    "no augmentation":      "augment.enabled=false",
    "learned PE":           "model.pos_encoding=learned",
    "L=2":                  "model.num_layers=2",
    "conv stem":            "model.conv_stem=true",
}'''),
    code('''import json, time, pandas as pd
rows = []
for name, extra in runs.items():
    slug = name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
    t0 = time.time()
    !python -m src.train --config configs/asl_transformer.yaml --set data.root={DATA} out_dir={OUT}/{slug} train.num_workers=4 {FAST} {extra} > {OUT}_{slug}.txt 2>&1
    r = json.load(open(f"{OUT}/{slug}/results.json"))
    rows.append({"run": name, "params_M": round(r["num_params"] / 1e6, 2), "minutes": round((time.time() - t0) / 60, 1),
                 "val_top1": r["val"]["top1"], "test_top1": r["test"]["top1"], "test_top5": r["test"]["top5"],
                 "test_macro_f1": r["test"]["macro_f1"]})
    print(rows[-1])
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/summary.csv", index=False)
df.round(4)'''),
    code("!rm -rf /kaggle/working/sign2text"),
]

NB5 = [
    md("""
# 05 · Motion features + stronger regularization (full 250 signs)
Attach: the output of notebook 01. Accelerator: GPU. Baseline (notebook 02): test top-1 0.626, val 0.619.
- **A** `asl_motion.yaml`: + displacement over 1 and 2 frames (input 178 -> 534), same training as 02.
- **B** `asl_motion_reg.yaml`: A + dropout 0.3, weight decay 0.08, stronger augmentation, 120 epochs.
The run with the best validation accuracy is evaluated and exported to ONNX.
"""),
    code(SETUP),
    code('''DATA = os.path.dirname(sorted(glob.glob("/kaggle/input/**/islr-processed/meta.json", recursive=True))[0])
OUT = "/kaggle/working/runs"
print("data:", DATA)'''),
    code("!python -m src.train --config configs/asl_motion.yaml --set data.root={DATA} out_dir={OUT}/asl_motion"),
    code("!python -m src.train --config configs/asl_motion_reg.yaml --set data.root={DATA} out_dir={OUT}/asl_motion_reg"),
    code('''import json, pandas as pd
rows = [{"run": "baseline (nb 02)", "val_top1": 0.6192, "test_top1": 0.6263, "test_top5": 0.8316, "test_macro_f1": 0.6229}]
for name in ["asl_motion", "asl_motion_reg"]:
    r = json.load(open(f"{OUT}/{name}/results.json"))
    rows.append({"run": name, "val_top1": r["val"]["top1"], "test_top1": r["test"]["top1"],
                 "test_top5": r["test"]["top5"], "test_macro_f1": r["test"]["macro_f1"]})
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/summary.csv", index=False)
best = max(rows[1:], key=lambda r: r["val_top1"])["run"]   # chosen on validation, not test
print("best on validation:", best)
df.round(4)'''),
    code('''!python -m src.evaluate --ckpt {OUT}/{best}/best.pt --split test
!python -m src.export_onnx --ckpt {OUT}/{best}/best.pt --out {OUT}/{best}/model.onnx'''),
    code("!rm -rf /kaggle/working/sign2text"),
]

NB6 = [
    md("""
# 06 · Smaller, faster models with motion features (full 250 signs)
Attach: the output of notebook 01. Accelerator: GPU. Reference (notebook 05, `asl_motion`, 4 layers, d=192):
val 0.639, test 0.655. Same data, split, seed and 80 epochs; only the size changes.
"""),
    code(SETUP),
    code('''DATA = os.path.dirname(sorted(glob.glob("/kaggle/input/**/islr-processed/meta.json", recursive=True))[0])
OUT = "/kaggle/working/runs"
runs = {
    "motion_L2":      "model.num_layers=2",
    "motion_L2_d128": "model.num_layers=2 model.d_model=128",
}'''),
    code('''for name, extra in runs.items():
    print("=" * 20, name)
    !python -m src.train --config configs/asl_motion.yaml --set data.root={DATA} out_dir={OUT}/{name} {extra}
    !python -m src.export_onnx --ckpt {OUT}/{name}/best.pt --out {OUT}/{name}/model.onnx'''),
    code('''import json, pandas as pd
rows = [{"run": "motion_L4 (nb 05)", "params_M": 1.34, "val_top1": 0.6386, "test_top1": 0.6549, "test_top5": 0.8509, "test_macro_f1": 0.6537}]
for name in runs:
    r = json.load(open(f"{OUT}/{name}/results.json"))
    rows.append({"run": name, "params_M": round(r["num_params"] / 1e6, 2), "val_top1": r["val"]["top1"],
                 "test_top1": r["test"]["top1"], "test_top5": r["test"]["top5"], "test_macro_f1": r["test"]["macro_f1"]})
df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/summary.csv", index=False)
df.round(4)'''),
    code("!rm -rf /kaggle/working/sign2text"),
]

for name, cells, gpu in [("01_preprocess", NB1, False), ("02_train_asl", NB2, True), ("03_finetune_tn", NB3, True), ("04_ablations", NB4, True), ("05_motion", NB5, True), ("06_fast", NB6, True)]:
    (HERE / f"{name}.ipynb").write_text(json.dumps(notebook(cells, gpu), indent=1))
    print("wrote", HERE / f"{name}.ipynb")

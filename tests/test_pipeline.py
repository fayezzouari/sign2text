"""Preprocessing, augmentation and an end-to-end train/export smoke test on synthetic data."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src import landmarks as L
from src.augment import Augmenter, mirror
from src.preprocess import NUM_FRAMES, preprocess_clip


def fake_raw(t=40, seed=0, hands=True):
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.3, 0.7, size=(t, L.N_POINTS, 3)).astype(np.float32)
    raw[:, L.L_SHOULDER, :2] = [0.6, 0.6]
    raw[:, L.R_SHOULDER, :2] = [0.4, 0.6]
    if not hands:
        raw[:, L.HANDS] = np.nan
    return raw


def test_normalization_centers_on_shoulders():
    clip, n = preprocess_clip(fake_raw())
    assert clip.shape == (NUM_FRAMES, L.N_POINTS, 2) and n == 40
    assert np.allclose(clip[:n, L.L_SHOULDER], [0.5, 0.0], atol=1e-5)
    assert np.allclose(clip[:n, L.R_SHOULDER], [-0.5, 0.0], atol=1e-5)
    assert (clip[n:] == 0).all()


def test_handless_frames_dropped_and_long_clips_resampled():
    raw = fake_raw(200)
    raw[:50, L.HANDS] = np.nan
    clip, n = preprocess_clip(raw)
    assert n == NUM_FRAMES and np.isfinite(clip).all()
    _, n2 = preprocess_clip(fake_raw(10, hands=False))
    assert n2 == 10  # nothing has hands -> keep everything


def test_missing_hand_filled_with_zero():
    raw = fake_raw()
    raw[:, L.LEFT_HAND] = np.nan
    clip, n = preprocess_clip(raw)
    assert (clip[:n, L.LEFT_HAND] == 0).all()


def test_parquet_layout():
    rows = []
    for f in range(3):
        for typ, n in [("face", 468), ("left_hand", 21), ("pose", 33), ("right_hand", 21)]:
            for i in range(n):
                rows.append({"frame": 10 + f, "type": typ, "landmark_index": i,
                             "x": f + i / 1000, "y": 0.0, "z": 0.0})
    arr = L.parquet_to_array(pd.DataFrame(rows))
    assert arr.shape == (3, L.N_POINTS, 3)
    assert arr[2, L.LIPS_IDX[0], 0] == pytest.approx(2 + 61 / 1000)
    assert arr[1, L.POSE_IDX[1], 0] == pytest.approx(1 + 11 / 1000)


def test_mirror_twice_is_identity_and_swaps_hands():
    clip, n = preprocess_clip(fake_raw())
    m, _ = mirror(clip, n)
    assert np.allclose(m[:n, L.RIGHT_HAND, 0], -clip[:n, L.LEFT_HAND, 0])
    mm, _ = mirror(m, n)
    assert np.allclose(mm, clip)


def test_augmenter_keeps_shape_and_padding():
    clip, n = preprocess_clip(fake_raw())
    aug = Augmenter({"mirror": 1, "affine": 1, "speed": 1, "frame_drop": 1, "landmark_dropout": 1}, seed=0)
    for _ in range(20):
        out, m = aug(clip, n)
        assert out.shape == clip.shape and 2 <= m <= NUM_FRAMES
        assert (out[m:] == 0).all()


def make_cache(root, n_signers=6, n_signs=4, reps=5):
    clips, lengths, labels, signers = [], [], [], []
    for s in range(n_signers):
        for c in range(n_signs):
            for r in range(reps):
                raw = fake_raw(30, seed=s * 1000 + c * 10 + r)
                raw[:, L.HANDS, 0] += 0.1 * c  # make classes separable
                clip, n = preprocess_clip(raw)
                clips.append(clip); lengths.append(n); labels.append(c); signers.append(f"p{s}")
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "X.npy", np.stack(clips).astype(np.float16))
    np.save(root / "lengths.npy", np.array(lengths, np.int16))
    np.save(root / "labels.npy", np.array(labels))
    np.save(root / "signers.npy", np.array(signers))
    (root / "meta.json").write_text(json.dumps({"label_names": [f"sign{i}" for i in range(n_signs)]}))


def test_train_finetune_export(tmp_path):
    from src.export_onnx import export
    from src.train import load_config, train

    make_cache(tmp_path / "cache")
    base = ["data.root=" + str(tmp_path / "cache"), "data.n_val_signers=1", "data.n_test_signers=1",
            "train.epochs=3", "train.batch_size=16", "train.num_workers=0", "train.warmup_epochs=1",
            "model.d_model=32", "model.num_layers=1", "log.wandb=false"]
    cfg = load_config("configs/asl_transformer.yaml", base + ["out_dir=" + str(tmp_path / "asl")])
    res = train(cfg)
    assert (tmp_path / "asl" / "best.pt").exists() and "test" in res

    # resume continues from last.pt without error
    cfg["train"]["epochs"] = 4
    train(cfg, resume=True)

    ft = load_config("configs/tn_finetune.yaml", base + [
        "out_dir=" + str(tmp_path / "tn"), "train.init_from=" + str(tmp_path / "asl" / "best.pt"),
        "train.freeze_epochs=1", "data.max_clips_per_sign=5", "data.test_signers=[p0]"])
    res = train(ft)
    assert res["test"]["n"] == 4 * 5

    onnx_path = export(tmp_path / "tn" / "best.pt", tmp_path / "model.onnx")
    meta = json.loads(onnx_path.with_suffix(".json").read_text())
    assert meta["in_dim"] == 2 * len(meta["point_idx"])
    torch.set_num_threads(1)


def test_motion_features():
    from src.preprocess import make_features, motion

    clip, n = preprocess_clip(fake_raw(20))
    clip[5, L.LEFT_HAND] = 0  # left hand missing in frame 5
    d = motion(clip, n, 1)
    assert (d[0] == 0).all() and (d[n:] == 0).all()
    assert np.allclose(d[3], clip[3] - clip[2])
    assert (d[5, L.LEFT_HAND] == 0).all() and (d[6, L.LEFT_HAND] == 0).all()
    x = make_features(clip, n, L.select_points(["hands"]), [1, 2])
    assert x.shape == (NUM_FRAMES, 42 * 2 * 3)


def test_motion_train_export_and_app(tmp_path):
    from app.live import Recognizer
    from src.export_onnx import export
    from src.train import load_config, train

    make_cache(tmp_path / "cache")
    cfg = load_config("configs/asl_motion_reg.yaml", [
        "data.root=" + str(tmp_path / "cache"), "data.n_val_signers=1", "data.n_test_signers=1",
        "train.epochs=2", "train.batch_size=16", "train.num_workers=0", "train.warmup_epochs=1",
        "model.d_model=32", "model.num_layers=1", "out_dir=" + str(tmp_path / "run")])
    assert cfg["data"]["motion_lags"] == [1, 2] and cfg["model"]["dropout"] == 0.3
    train(cfg)
    onnx_path = export(tmp_path / "run" / "best.pt", tmp_path / "m.onnx")
    meta = json.loads(onnx_path.with_suffix(".json").read_text())
    assert meta["motion_lags"] == [1, 2] and meta["in_dim"] == 89 * 2 * 3
    rec = Recognizer(onnx_path)
    p = rec.probs(fake_raw(25))
    assert p.shape == (4,) and abs(p.sum() - 1) < 1e-5

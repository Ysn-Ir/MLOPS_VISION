"""Tests for dynamic class registration, single-session new-class splitting, and automated retraining."""

import numpy as np
import pandas as pd
import yaml

from src.data.preprocess import split_by_session
from src.data.validate import FEATURE_COLUMNS
from src.pipelines.retrain import register_gesture_class, run_retrain_pipeline


def _make_pose_rows(label: int, session_id: str, count: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    center = np.zeros((21, 3), dtype=np.float32)
    center[0] = [0.5, 0.5, 0.0]
    center[9] = [0.5, 0.3, 0.0]
    center[8] = [0.1 * (label + 1), 0.2, 0.0]
    center[12] = [0.2, 0.1 * (label + 1), 0.0]
    for _ in range(count):
        pts = center + rng.normal(0, 0.01, size=(21, 3)).astype(np.float32)
        pts[0] = [0.5, 0.5, 0.0]
        pts[9] = [0.5, 0.3, 0.0]
        row = dict(zip(FEATURE_COLUMNS, pts.reshape(-1)))
        row["label"] = label
        row["session_id"] = session_id
        rows.append(row)
    return rows


def test_split_by_session_handles_single_session_new_class():
    rows = []
    for sid in ("s1", "s2", "s3"):
        for lbl in range(3):
            rows.extend(_make_pose_rows(lbl, sid, count=10, seed=lbl + hash(sid) % 100))
    # New class 3 recorded in only ONE new session
    rows.extend(_make_pose_rows(3, "new_session", count=20, seed=999))
    df = pd.DataFrame(rows)

    tr, va, te = split_by_session(df)
    assert set(tr["label"].unique()) == {0, 1, 2, 3}
    assert set(va["label"].unique()) == {0, 1, 2, 3}
    assert set(te["label"].unique()) == {0, 1, 2, 3}


def test_register_class_and_automated_retrain_pipeline(tmp_path):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    meta_dir = tmp_path / "metadata"
    art_dir = tmp_path / "artifacts"
    raw_dir.mkdir()

    cfg = {
        "project": {"name": "GestureOps", "version": "0.1.0"},
        "classes": {0: "OPEN_PALM", 1: "FIST"},
        "actions": {"OPEN_PALM": "Pause", "FIST": "Stop"},
        "paths": {
            "raw_data_dir": str(raw_dir),
            "processed_data_dir": str(proc_dir),
            "metadata_dir": str(meta_dir),
            "artifacts_dir": str(art_dir),
        },
    }
    prm = {
        "data": {"num_features": 63, "num_classes": 2, "train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15, "random_seed": 42},
        "preprocessing": {"translation_norm": True, "scale_norm": True, "rotation_norm": False},
        "training": {"experiment_name": "test-retrain", "batch_size": 16, "epochs": 25, "learning_rate": 0.005, "hidden_dims": [32], "dropout": 0.0, "early_stopping_patience": 10, "random_seed": 42},
    }
    cfg_path = tmp_path / "config.yaml"
    prm_path = tmp_path / "params.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"), sort_keys=False)
    yaml.safe_dump(prm, open(prm_path, "w"), sort_keys=False)

    # Register a brand-new class 2 dynamically
    new_id, new_name, new_action = register_gesture_class("WAVE_HELLO", "Wave", cfg_path, prm_path)
    assert new_id == 2
    assert new_name == "WAVE_HELLO"
    assert new_action == "Wave"

    # Write 3 sessions for classes 0, 1 and 1 single session for the new class 2
    for idx, sid in enumerate(("s1", "s2", "s3")):
        s_rows = _make_pose_rows(0, sid, 20, seed=10 + idx) + _make_pose_rows(1, sid, 20, seed=20 + idx)
        if idx == 0:
            s_rows += _make_pose_rows(2, sid, 25, seed=30)
        pd.DataFrame(s_rows).to_csv(raw_dir / f"{sid}.csv", index=False)

    reloaded = []
    result = run_retrain_pipeline(
        config_path=cfg_path,
        params_path=prm_path,
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        min_f1_to_promote=0.5,
        on_model_promoted=lambda p: reloaded.append(p),
    )

    assert result["promoted"] is True
    assert result["num_classes"] == 3
    assert result["class_names"] == ["OPEN_PALM", "FIST", "WAVE_HELLO"]
    assert (art_dir / "best_model.pt").exists()
    assert len(reloaded) == 1

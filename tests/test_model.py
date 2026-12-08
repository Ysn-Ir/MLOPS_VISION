"""Unit and smoke tests for GestureMLP, checkpointing, evaluation, and MLflow training."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.validate import FEATURE_COLUMNS
from src.models.classifier import GestureMLP, load_checkpoint, save_checkpoint, set_seed
from src.models.train import train_single_run


def test_mlp_forward_output_shape():
    model = GestureMLP(input_dim=63, hidden_dims=(128, 64), num_classes=6, dropout=0.2)
    x = torch.randn(16, 63)
    logits = model(x)
    assert logits.shape == (16, 6)


def test_set_seed_reproducibility():
    set_seed(123)
    m1 = GestureMLP(hidden_dims=(64,), dropout=0.0)
    x = torch.randn(4, 63)
    out1 = m1(x)

    set_seed(123)
    m2 = GestureMLP(hidden_dims=(64,), dropout=0.0)
    x2 = torch.randn(4, 63)
    out2 = m2(x2)

    torch.testing.assert_close(out1, out2)


def test_checkpoint_save_and_load_roundtrip(tmp_path):
    model = GestureMLP(input_dim=63, hidden_dims=(64,), num_classes=6, dropout=0.1)
    model.eval()
    ckpt_path = save_checkpoint(model, tmp_path / "model.pt", metadata={"version": "1"})

    loaded, meta = load_checkpoint(ckpt_path)
    x = torch.randn(5, 63)
    torch.testing.assert_close(model(x), loaded(x))
    assert meta["version"] == "1"


def test_train_single_run_logs_to_mlflow_and_saves_artifacts(tmp_path):
    rng = np.random.default_rng(42)

    def _write_split(filename: str, rows_per_class: int) -> Path:
        rows = []
        for label in range(6):
            center = np.zeros(63, dtype=np.float32)
            center[label * 10 : (label + 1) * 10] = 2.0
            for _ in range(rows_per_class):
                feats = center + rng.normal(0, 0.1, size=63).astype(np.float32)
                row = dict(zip(FEATURE_COLUMNS, feats))
                row["label"] = label
                row["session_id"] = "syn"
                rows.append(row)
        p = tmp_path / filename
        pd.DataFrame(rows).to_csv(p, index=False)
        return p

    train_csv = _write_split("train.csv", 12)
    val_csv = _write_split("val.csv", 4)
    test_csv = _write_split("test.csv", 4)
    artifacts_dir = tmp_path / "artifacts"
    mlflow_db_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    result = train_single_run(
        train_csv=train_csv,
        val_csv=val_csv,
        test_csv=test_csv,
        class_names=["OPEN_PALM", "FIST", "THUMBS_UP", "VICTORY", "OK", "POINTING"],
        hidden_dims=(64,),
        dropout=0.0,
        learning_rate=0.01,
        batch_size=16,
        epochs=30,
        early_stopping_patience=10,
        experiment_name="test-gestureops",
        run_name="smoke-test",
        artifacts_dir=artifacts_dir,
        tracking_uri=mlflow_db_uri,
    )

    assert Path(result["checkpoint_path"]).exists()
    assert (artifacts_dir / "confusion_matrix_smoke-test.png").exists()
    assert result["test_metrics"]["accuracy"] >= 0.8

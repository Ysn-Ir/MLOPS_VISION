"""Unit tests for data validation and session-aware preprocessing."""

import json
import warnings

import numpy as np
import pandas as pd

from src.data.preprocess import preprocess_dataset
from src.data.validate import FEATURE_COLUMNS, load_raw_csvs, validate_dataframe


def _make_synthetic_df(sessions: tuple[str, ...] = ("s1", "s2", "s3", "s4")) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for sid in sessions:
        for label in range(6):
            for _ in range(5):
                pts = rng.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)
                pts[0] = [0.5, 0.5, 0.0]
                pts[9] = [0.5, 0.3, 0.0]
                row = dict(zip(FEATURE_COLUMNS, pts.reshape(-1)))
                row["label"] = label
                row["session_id"] = sid
                rows.append(row)
    return pd.DataFrame(rows)


def test_validate_dataframe_passes_on_valid_data():
    df = _make_synthetic_df()
    report = validate_dataframe(df)
    assert report.is_valid is True
    assert report.num_rows == 120
    assert report.num_sessions == 4


def test_validate_dataframe_catches_bad_label_and_nan():
    df = _make_synthetic_df()
    df.loc[0, "label"] = 99
    df.loc[1, "x0"] = np.nan

    report = validate_dataframe(df)
    assert report.is_valid is False
    assert any("Invalid label" in e for e in report.errors)
    assert any("non-finite" in e for e in report.errors)


def test_preprocess_splits_without_session_leakage(tmp_path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    metadata_dir = tmp_path / "metadata"
    raw_dir.mkdir()

    df = _make_synthetic_df(("s1", "s2", "s3", "s4", "s5"))
    df.to_csv(raw_dir / "session_all.csv", index=False)

    meta = preprocess_dataset(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        metadata_dir=metadata_dir,
        valid_labels=list(range(6)),
    )

    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "validation.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    train_s = set(train_df["session_id"])
    val_s = set(val_df["session_id"])
    test_s = set(test_df["session_id"])

    assert train_s.isdisjoint(val_s)
    assert train_s.isdisjoint(test_s)
    assert val_s.isdisjoint(test_s)

    # Wrist (x0, y0, z0) must be 0 after translation normalization
    np.testing.assert_allclose(train_df[["x0", "y0", "z0"]].to_numpy(), 0.0, atol=1e-6)
    assert (metadata_dir / "dataset_metadata.json").exists()
    loaded_meta = json.loads((metadata_dir / "dataset_metadata.json").read_text(encoding="utf-8"))
    assert loaded_meta["total_rows"] == meta["total_rows"]


def test_load_raw_csvs_skips_header_only_sessions_without_warning(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    df = _make_synthetic_df(("s1", "s2"))
    df.to_csv(raw_dir / "session_full.csv", index=False)
    df.iloc[0:0].to_csv(raw_dir / "session_empty.csv", index=False)
    (raw_dir / "session_zero_bytes.csv").write_text("", encoding="utf-8")

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        loaded = load_raw_csvs(raw_dir)

    assert len(loaded) == len(df)
    assert set(loaded["session_id"]) == {"s1", "s2"}

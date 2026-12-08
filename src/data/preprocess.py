"""Preprocessing and session-aware dataset splitting for GestureOps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import yaml

from src.data.validate import FEATURE_COLUMNS, load_raw_csvs, validate_dataframe
from src.vision.landmarks import normalize_landmarks


def split_by_session(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train/val/test without sharing any session_id across splits."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    sessions = df["session_id"].astype(str).unique()
    if len(sessions) < 3:
        raise ValueError(
            f"Need at least 3 distinct recording sessions for train/val/test split, found {len(sessions)}."
        )

    groups = df["session_id"].astype(str)

    # First split: train vs (val + test)
    gss_train = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=random_seed)
    train_idx, temp_idx = next(gss_train.split(df, df["label"], groups=groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    # Second split: val vs test from remaining sessions
    relative_val = val_ratio / (val_ratio + test_ratio)
    temp_groups = temp_df["session_id"].astype(str)
    if temp_groups.nunique() < 2:
        raise ValueError("Not enough sessions left in temp split to separate validation and test.")

    gss_val = GroupShuffleSplit(n_splits=1, train_size=relative_val, random_state=random_seed)
    val_idx, test_idx = next(gss_val.split(temp_df, temp_df["label"], groups=temp_groups))
    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)

    return train_df, val_df, test_df


def normalize_dataframe(
    df: pd.DataFrame,
    translation_norm: bool = True,
    scale_norm: bool = True,
) -> pd.DataFrame:
    """Apply shared landmark normalization to all rows of a DataFrame."""
    raw_features = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    normalized = np.vstack(
        [
            normalize_landmarks(
                row,
                translation_norm=translation_norm,
                scale_norm=scale_norm,
            )
            for row in raw_features
        ]
    )
    out = pd.DataFrame(normalized, columns=FEATURE_COLUMNS)
    out["label"] = df["label"].astype(int).to_numpy()
    out["session_id"] = df["session_id"].astype(str).to_numpy()
    return out


def preprocess_dataset(
    raw_dir: str | Path,
    processed_dir: str | Path,
    metadata_dir: str | Path,
    valid_labels: list[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    translation_norm: bool = True,
    scale_norm: bool = True,
    random_seed: int = 42,
) -> Dict[str, object]:
    """Validate raw CSVs, normalize landmarks, split by session, and save artifacts."""
    df = load_raw_csvs(raw_dir)
    report = validate_dataframe(df, valid_labels=valid_labels)
    if not report.is_valid:
        raise ValueError(f"Raw dataset validation failed: {report.errors}")

    norm_df = normalize_dataframe(
        df,
        translation_norm=translation_norm,
        scale_norm=scale_norm,
    )
    train_df, val_df, test_df = split_by_session(
        norm_df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
    )

    processed_path = Path(processed_dir)
    processed_path.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(processed_path / "train.csv", index=False)
    val_df.to_csv(processed_path / "validation.csv", index=False)
    test_df.to_csv(processed_path / "test.csv", index=False)

    metadata: Dict[str, object] = {
        "total_rows": int(len(norm_df)),
        "preprocessing": {
            "translation_norm": translation_norm,
            "scale_norm": scale_norm,
        },
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "sessions": sorted(train_df["session_id"].unique().tolist()),
                "class_counts": {int(k): int(v) for k, v in train_df["label"].value_counts().sort_index().items()},
            },
            "validation": {
                "rows": int(len(val_df)),
                "sessions": sorted(val_df["session_id"].unique().tolist()),
                "class_counts": {int(k): int(v) for k, v in val_df["label"].value_counts().sort_index().items()},
            },
            "test": {
                "rows": int(len(test_df)),
                "sessions": sorted(test_df["session_id"].unique().tolist()),
                "class_counts": {int(k): int(v) for k, v in test_df["label"].value_counts().sort_index().items()},
            },
        },
    }

    metadata_path = Path(metadata_dir)
    metadata_path.mkdir(parents=True, exist_ok=True)
    with open(metadata_path / "dataset_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and split GestureOps dataset.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open(args.params, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    meta = preprocess_dataset(
        raw_dir=config["paths"]["raw_data_dir"],
        processed_dir=config["paths"]["processed_data_dir"],
        metadata_dir=config["paths"]["metadata_dir"],
        valid_labels=[int(k) for k in config["classes"].keys()],
        train_ratio=params["data"]["train_ratio"],
        val_ratio=params["data"]["val_ratio"],
        test_ratio=params["data"]["test_ratio"],
        translation_norm=params["preprocessing"]["translation_norm"],
        scale_norm=params["preprocessing"]["scale_norm"],
        random_seed=params["data"]["random_seed"],
    )
    print("Preprocessing complete:")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

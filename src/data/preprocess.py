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


def _split_temporal_blocks(
    sub_df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split contiguous time-ordered blocks per session (avoids adjacent-frame leakage)."""
    train_parts, val_parts, test_parts = [], [], []
    for _, grp in sub_df.groupby("session_id", sort=False):
        n = len(grp)
        if n < 3:
            train_parts.append(grp)
            continue
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        train_parts.append(grp.iloc[:n_train])
        val_parts.append(grp.iloc[n_train : n_train + n_val])
        test_parts.append(grp.iloc[n_train + n_val :])

    empty = sub_df.iloc[0:0]
    return (
        pd.concat(train_parts, ignore_index=True) if train_parts else empty.copy(),
        pd.concat(val_parts, ignore_index=True) if val_parts else empty.copy(),
        pd.concat(test_parts, ignore_index=True) if test_parts else empty.copy(),
    )


def split_by_session(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split DataFrame into train/val/test by session_id, with temporal-block fallback for new classes."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    sessions = df["session_id"].astype(str).unique()
    if len(sessions) < 3:
        # Fallback for early single/two-session datasets with new classes: contiguous block split per class.
        train_parts, val_parts, test_parts = [], [], []
        for _, cls_df in df.groupby("label", sort=True):
            tr, va, te = _split_temporal_blocks(cls_df, train_ratio, val_ratio)
            train_parts.append(tr)
            val_parts.append(va)
            test_parts.append(te)
        return (
            pd.concat(train_parts, ignore_index=True),
            pd.concat(val_parts, ignore_index=True),
            pd.concat(test_parts, ignore_index=True),
        )

    all_labels = set(df["label"].unique())
    underrepresented_labels = {
        lbl for lbl, grp in df.groupby("label") if grp["session_id"].astype(str).nunique() < 3
    }

    multi_df = df[~df["label"].isin(underrepresented_labels)].reset_index(drop=True)
    extra_df = df[df["label"].isin(underrepresented_labels)].reset_index(drop=True)

    if len(multi_df) > 0 and multi_df["session_id"].astype(str).nunique() >= 3:
        groups = multi_df["session_id"].astype(str)
        gss_train = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=random_seed)
        train_idx, temp_idx = next(gss_train.split(multi_df, multi_df["label"], groups=groups))
        train_df = multi_df.iloc[train_idx].reset_index(drop=True)
        temp_df = multi_df.iloc[temp_idx].reset_index(drop=True)

        relative_val = val_ratio / (val_ratio + test_ratio)
        temp_groups = temp_df["session_id"].astype(str)
        if temp_groups.nunique() < 2:
            # With 3 sessions, keep 1 for val, 1 for test, and remaining in train (zero session leakage).
            rng = np.random.default_rng(random_seed)
            shuffled_sessions = list(multi_df["session_id"].astype(str).unique())
            rng.shuffle(shuffled_sessions)
            val_sessions = {shuffled_sessions[0]}
            test_sessions = {shuffled_sessions[1]}
            train_sessions = set(shuffled_sessions[2:])
            s_col = multi_df["session_id"].astype(str)
            train_df = multi_df[s_col.isin(train_sessions)].reset_index(drop=True)
            val_df = multi_df[s_col.isin(val_sessions)].reset_index(drop=True)
            test_df = multi_df[s_col.isin(test_sessions)].reset_index(drop=True)
        else:
            gss_val = GroupShuffleSplit(n_splits=1, train_size=relative_val, random_state=random_seed)
            val_idx, test_idx = next(gss_val.split(temp_df, temp_df["label"], groups=temp_groups))
            val_df = temp_df.iloc[val_idx].reset_index(drop=True)
            test_df = temp_df.iloc[test_idx].reset_index(drop=True)
    else:
        empty = df.iloc[0:0]
        train_df, val_df, test_df = empty.copy(), empty.copy(), empty.copy()
        extra_df = df

    # Ensure underrepresented / newly added classes still appear in train, val, and test.
    if len(extra_df) > 0:
        for _, cls_df in extra_df.groupby("label", sort=True):
            tr, va, te = _split_temporal_blocks(cls_df, train_ratio, val_ratio)
            train_df = pd.concat([train_df, tr], ignore_index=True)
            val_df = pd.concat([val_df, va], ignore_index=True)
            test_df = pd.concat([test_df, te], ignore_index=True)

    # Verify every label made it into train if it had enough samples.
    missing_train = all_labels - set(train_df["label"].unique())
    if missing_train:
        raise ValueError(f"Labels missing from train split after splitting: {sorted(missing_train)}")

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

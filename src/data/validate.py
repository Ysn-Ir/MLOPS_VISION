"""Dataset schema and quality validation for raw GestureOps CSVs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import yaml

from src.vision.landmarks import NUM_LANDMARKS

FEATURE_COLUMNS: List[str] = [
    f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in ("x", "y", "z")
]
REQUIRED_COLUMNS: List[str] = [*FEATURE_COLUMNS, "label", "session_id"]


@dataclass
class ValidationReport:
    """Summary of dataset validation checks."""

    is_valid: bool
    num_rows: int
    num_sessions: int
    class_counts: Dict[int, int] = field(default_factory=dict)
    session_counts: Dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    errors: List[str] = field(default_factory=list)


def validate_dataframe(
    df: pd.DataFrame,
    valid_labels: Iterable[int] = range(12),
) -> ValidationReport:
    """Validate raw landmark DataFrame schema, values, labels, and session IDs."""
    errors: List[str] = []
    valid_label_set = set(int(x) for x in valid_labels)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols[:5]} (total {len(missing_cols)})")
        return ValidationReport(
            is_valid=False,
            num_rows=len(df),
            num_sessions=0,
            errors=errors,
        )

    if len(df) == 0:
        errors.append("Dataset is empty (0 rows).")
        return ValidationReport(is_valid=False, num_rows=0, num_sessions=0, errors=errors)

    features = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(features)):
        nan_count = int(np.isnan(features).sum())
        inf_count = int(np.isinf(features).sum())
        errors.append(f"Feature columns contain non-finite values (NaN={nan_count}, inf={inf_count}).")

    if df["label"].isna().any():
        errors.append("Column 'label' contains missing values.")
    else:
        labels = df["label"].astype(int)
        invalid_labels = set(labels.unique()) - valid_label_set
        if invalid_labels:
            errors.append(f"Invalid label values found: {sorted(invalid_labels)}")

    if df["session_id"].isna().any() or (df["session_id"].astype(str).str.strip() == "").any():
        errors.append("Column 'session_id' contains empty or missing values.")

    class_counts = (
        df["label"].dropna().astype(int).value_counts().sort_index().to_dict()
        if "label" in df.columns
        else {}
    )
    session_counts = (
        df["session_id"].dropna().astype(str).value_counts().sort_index().to_dict()
        if "session_id" in df.columns
        else {}
    )
    duplicate_rows = int(df.duplicated(subset=FEATURE_COLUMNS).sum())

    return ValidationReport(
        is_valid=len(errors) == 0,
        num_rows=len(df),
        num_sessions=len(session_counts),
        class_counts={int(k): int(v) for k, v in class_counts.items()},
        session_counts={str(k): int(v) for k, v in session_counts.items()},
        duplicate_rows=duplicate_rows,
        errors=errors,
    )


def load_raw_csvs(raw_dir: str | Path) -> pd.DataFrame:
    """Load and concatenate all non-empty CSV files in raw_dir.

    Recording a session but stopping before any hand is detected leaves a
    header-only CSV. Concatenating those empty frames triggers a pandas
    FutureWarning (and contributes no data), so they are skipped explicitly.
    All-NA columns are dropped per-frame before concatenation to keep pandas'
    historical dtype inference without the deprecation warning.
    """
    raw_path = Path(raw_dir)
    csv_files = sorted(raw_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_path}")

    frames = []
    for path in csv_files:
        try:
            frame = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            continue
        if frame.empty or frame.dropna(how="all").empty:
            continue
        frames.append(frame.dropna(axis=1, how="all"))

    if not frames:
        raise FileNotFoundError(f"No non-empty CSV files found in {raw_path}")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate raw GestureOps dataset CSVs.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    raw_dir = Path(config["paths"]["raw_data_dir"])
    valid_labels = [int(k) for k in config["classes"].keys()]

    df = load_raw_csvs(raw_dir)
    report = validate_dataframe(df, valid_labels=valid_labels)

    print(f"Rows: {report.num_rows} | Sessions: {report.num_sessions} | Duplicates: {report.duplicate_rows}")
    print(f"Class counts: {report.class_counts}")
    print(f"Session counts: {report.session_counts}")

    if not report.is_valid:
        for err in report.errors:
            print(f"ERROR: {err}")
        raise SystemExit(1)

    print("Validation PASSED.")


if __name__ == "__main__":
    main()

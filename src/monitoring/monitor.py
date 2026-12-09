"""Inference logging and data/prediction drift monitoring for GestureOps."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd

from src.data.validate import FEATURE_COLUMNS

MONITOR_COLUMNS = [*FEATURE_COLUMNS, "predicted_gesture", "confidence", "inference_time_ms", "timestamp"]


class InferenceLogger:
    """Appends structured inference events to a CSV file for drift monitoring."""

    def __init__(self, log_path: str | Path = "artifacts/inference_log.csv") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(
        self,
        features: Sequence[float],
        predicted_gesture: str,
        confidence: float,
        inference_time_ms: float,
    ) -> None:
        """Append a single inference event in a thread-safe manner."""
        if len(features) != len(FEATURE_COLUMNS):
            raise ValueError(f"Expected {len(FEATURE_COLUMNS)} features, got {len(features)}.")

        timestamp = datetime.now(timezone.utc).isoformat()
        with self._lock:
            write_header = not self.log_path.exists()
            with open(self.log_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(MONITOR_COLUMNS)
                writer.writerow([*features, predicted_gesture, confidence, inference_time_ms, timestamp])


def compute_basic_drift_summary(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    mean_shift_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Compute lightweight feature mean-shift and confidence summary without external deps."""
    ref_means = reference_df[FEATURE_COLUMNS].mean()
    cur_means = current_df[FEATURE_COLUMNS].mean()
    abs_shifts = (cur_means - ref_means).abs()

    drifted_features = abs_shifts[abs_shifts > mean_shift_threshold].index.tolist()

    summary: Dict[str, Any] = {
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "max_mean_shift": float(abs_shifts.max()),
        "drifted_feature_count": len(drifted_features),
        "drifted_features": drifted_features[:10],
    }

    if "confidence" in current_df.columns:
        summary["avg_confidence"] = float(current_df["confidence"].mean())
    if "predicted_gesture" in current_df.columns:
        summary["prediction_distribution"] = {
            str(k): int(v)
            for k, v in current_df["predicted_gesture"].value_counts().items()
        }

    return summary


def generate_evidently_report(
    reference_csv: str | Path,
    current_csv: str | Path,
    output_html: str | Path = "artifacts/drift_report.html",
) -> Path:
    """Generate an Evidently HTML drift report comparing current inference logs to training data."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError as exc:
        raise ImportError(
            "Evidently could not be imported. Install a compatible pair, e.g. "
            "`pip install 'pandas>=2.2,<3' 'evidently>=0.7,<0.8'` "
            f"(original error: {exc})"
        ) from exc

    # Skip wrist origin (x0, y0, z0) since translation normalization sets them identically to 0.0.
    active_cols = FEATURE_COLUMNS[3:]
    ref_df = pd.read_csv(reference_csv)[active_cols]
    cur_df = pd.read_csv(current_csv)[active_cols]

    report = Report([DataDriftPreset()])
    snapshot = report.run(cur_df, ref_df)

    out_path = Path(output_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out_path))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GestureOps drift monitoring report.")
    parser.add_argument("--reference", default="data/processed/train.csv")
    parser.add_argument("--current", default="artifacts/inference_log.csv")
    parser.add_argument("--output", default="artifacts/drift_report.html")
    args = parser.parse_args()

    ref_df = pd.read_csv(args.reference)
    cur_df = pd.read_csv(args.current)
    summary = compute_basic_drift_summary(ref_df, cur_df)
    print("Drift summary:", summary)

    out = generate_evidently_report(args.reference, args.current, args.output)
    print(f"Evidently report saved to {out}")


if __name__ == "__main__":
    main()

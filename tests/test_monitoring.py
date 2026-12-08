"""Unit tests for inference logging and drift summary."""

import numpy as np
import pandas as pd
import pytest

from src.data.validate import FEATURE_COLUMNS
from src.monitoring.monitor import (
    InferenceLogger,
    compute_basic_drift_summary,
    generate_evidently_report,
)


def test_inference_logger_and_drift_summary(tmp_path):
    log_path = tmp_path / "inference_log.csv"
    logger = InferenceLogger(log_path)

    ref_data = pd.DataFrame(
        np.zeros((20, len(FEATURE_COLUMNS)), dtype=np.float32),
        columns=FEATURE_COLUMNS,
    )

    for _ in range(5):
        shifted = np.full(len(FEATURE_COLUMNS), 0.5, dtype=np.float32)
        logger.log(shifted.tolist(), predicted_gesture="FIST", confidence=0.88, inference_time_ms=2.1)

    cur_df = pd.read_csv(log_path)
    summary = compute_basic_drift_summary(ref_data, cur_df, mean_shift_threshold=0.25)

    assert summary["current_rows"] == 5
    assert summary["drifted_feature_count"] == len(FEATURE_COLUMNS)
    assert summary["avg_confidence"] == pytest.approx(0.88)
    assert summary["prediction_distribution"] == {"FIST": 5}


def test_generate_evidently_report_creates_html(tmp_path):
    rng = np.random.default_rng(7)
    ref_df = pd.DataFrame(
        rng.normal(0.0, 0.2, size=(30, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    cur_df = pd.DataFrame(
        rng.normal(0.4, 0.2, size=(20, len(FEATURE_COLUMNS))),
        columns=FEATURE_COLUMNS,
    )
    ref_csv = tmp_path / "ref.csv"
    cur_csv = tmp_path / "cur.csv"
    out_html = tmp_path / "drift.html"
    ref_df.to_csv(ref_csv, index=False)
    cur_df.to_csv(cur_csv, index=False)

    saved = generate_evidently_report(ref_csv, cur_csv, out_html)
    assert saved.exists()
    assert saved.stat().st_size > 1000

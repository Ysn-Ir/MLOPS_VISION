"""Unit tests for inference logging and drift summary."""

import numpy as np
import pandas as pd
import pytest

from src.data.validate import FEATURE_COLUMNS
from src.monitoring.monitor import InferenceLogger, compute_basic_drift_summary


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

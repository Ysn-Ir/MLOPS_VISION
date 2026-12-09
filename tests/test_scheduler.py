"""Tests for the scheduled drift monitor and automatic retraining trigger."""

import numpy as np
import pandas as pd
import yaml

from src.data.validate import FEATURE_COLUMNS
from src.monitoring.scheduler import DriftMonitor


def _write_dataset(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    reference = pd.DataFrame(
        np.zeros((20, len(FEATURE_COLUMNS)), dtype=np.float32),
        columns=FEATURE_COLUMNS,
    )
    reference["label"] = 0
    reference["session_id"] = "s1"
    reference.to_csv(processed / "train.csv", index=False)

    current = pd.DataFrame(
        np.full((10, len(FEATURE_COLUMNS)), 0.5, dtype=np.float32),
        columns=FEATURE_COLUMNS,
    )
    current["predicted_gesture"] = "FIST"
    current["confidence"] = 0.88
    current["inference_time_ms"] = 1.2
    current["timestamp"] = "2026-01-01T00:00:00+00:00"
    log_path = tmp_path / "inference_log.csv"
    current.to_csv(log_path, index=False)

    config = {"paths": {"processed_data_dir": str(processed)}}
    config_path = tmp_path / "config.yaml"
    yaml.safe_dump(config, open(config_path, "w"), sort_keys=False)
    return config_path, log_path


def test_drift_monitor_triggers_retrain_with_cooldown(tmp_path):
    config_path, log_path = _write_dataset(tmp_path)
    now = [1000.0]
    triggers = []

    monitor = DriftMonitor(
        config_path=config_path,
        log_path=log_path,
        trigger_retrain=lambda: triggers.append(now[0]) or True,
        get_pipeline_status=lambda: {"state": "idle"},
        interval_seconds=0,
        auto_retrain=True,
        max_drifted_features=5,
        min_avg_confidence=0.70,
        retrain_cooldown_seconds=100.0,
        now=lambda: now[0],
    )

    first = monitor.run_once()
    assert first["status"] == "drifted"
    assert first["drifted_feature_count"] == len(FEATURE_COLUMNS)
    assert first["triggered"] is True
    assert first["trigger_reason"] == "drift_threshold_exceeded"
    assert triggers == [1000.0]

    now[0] += 10
    second = monitor.run_once()
    assert second["triggered"] is False
    assert "retrain_cooldown_active" in second["trigger_reason"]
    assert len(triggers) == 1

    now[0] += 200
    third = monitor.run_once()
    assert third["triggered"] is True
    assert len(triggers) == 2

    status = monitor.get_status()
    assert status["checks"] == 3
    assert status["retrains_triggered"] == 2
    assert status["last_result"]["status"] == "drifted"


def test_drift_monitor_waits_for_data_and_respects_disabled_auto_retrain(tmp_path):
    config_path, log_path = _write_dataset(tmp_path)
    monitor = DriftMonitor(
        config_path=config_path,
        log_path=log_path,
        trigger_retrain=lambda: True,
        interval_seconds=0,
        auto_retrain=False,
    )
    result = monitor.run_once()
    assert result["triggered"] is False
    assert result["trigger_reason"] == "auto_retrain_disabled"

    missing_log = DriftMonitor(
        config_path=config_path,
        log_path=tmp_path / "missing.csv",
        interval_seconds=0,
    )
    missing = missing_log.run_once()
    assert missing["status"] == "waiting_for_data"
    assert missing["log_exists"] is False

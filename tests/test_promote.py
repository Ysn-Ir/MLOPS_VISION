"""Tests for local experiment inspection and manual champion promotion."""

from pathlib import Path

import pytest
import yaml

from src.models.classifier import GestureMLP, load_checkpoint, save_checkpoint
from src.pipelines.promote import list_local_experiments, promote_experiment


def _write_config(tmp_path: Path) -> Path:
    config = {
        "classes": {0: "OPEN_PALM", 1: "FIST"},
        "actions": {"OPEN_PALM": "Pause", "FIST": "Stop"},
        "paths": {"artifacts_dir": str(tmp_path / "artifacts")},
    }
    path = tmp_path / "config.yaml"
    yaml.safe_dump(config, open(path, "w"), sort_keys=False)
    return path


def _save_run(artifacts, name: str, f1: float, classes=("OPEN_PALM", "FIST")):
    model = GestureMLP(input_dim=63, hidden_dims=(8,), num_classes=len(classes), dropout=0.0)
    return save_checkpoint(
        model,
        artifacts / f"{name}.pt",
        metadata={
            "run_name": name,
            "class_names": list(classes),
            "test_metrics": {"f1_macro": f1, "accuracy": f1 + 0.01, "inference_latency_ms": 0.4},
        },
    )


def test_list_local_experiments_marks_champion(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _save_run(artifacts, "EXP-001", 0.80)
    _save_run(artifacts, "EXP-002", 0.90)
    champion = _save_run(artifacts, "EXP-001", 0.80)
    (artifacts / "best_model.pt").write_bytes(champion.read_bytes())

    report = list_local_experiments(artifacts, selection={"primary_metric": "f1_macro"})
    assert report["champion"]["run_name"] == "EXP-001"
    assert [run["run_name"] for run in report["runs"]] == ["EXP-002", "EXP-001"]
    assert report["runs"][0]["selection_score"] > report["runs"][1]["selection_score"]


def test_promote_experiment_replaces_champion_and_rejects_bad_inputs(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    config = _write_config(tmp_path)
    _save_run(artifacts, "EXP-001", 0.80)
    _save_run(artifacts, "EXP-002", 0.90)

    result = promote_experiment("EXP-002", artifacts, config, register=False)
    assert result["promoted"] is True
    _, champion_meta = load_checkpoint(artifacts / "best_model.pt")
    assert champion_meta["run_name"] == "EXP-002"

    with pytest.raises(FileNotFoundError):
        promote_experiment("EXP-999", artifacts, config, register=False)

    with pytest.raises(ValueError):
        promote_experiment("../EXP-001", artifacts, config, register=False)

    _save_run(artifacts, "EXP-003", 0.95, classes=("OPEN_PALM", "FIST", "WAVE"))
    with pytest.raises(ValueError):
        promote_experiment("EXP-003", artifacts, config, register=False)

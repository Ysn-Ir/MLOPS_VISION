"""Inspect locally trained experiment checkpoints and manually promote a chosen model."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
from typing import Any, Dict, Optional

import yaml

from src.models.classifier import load_checkpoint

RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
CHAMPION_FILENAME = "best_model.pt"


def _configured_classes(config_path: str | Path) -> list[str]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    classes = {int(k): str(v) for k, v in config["classes"].items()}
    return [classes[i] for i in sorted(classes)]


def _checkpoint_summary(path: Path) -> Dict[str, Any]:
    model, metadata = load_checkpoint(path, device="cpu")
    metrics = dict(metadata.get("test_metrics", {}))
    return {
        "run_name": str(metadata.get("run_name", path.stem)),
        "checkpoint": str(path),
        "mlflow_run_id": metadata.get("mlflow_run_id"),
        "num_classes": int(model.num_classes),
        "class_names": list(metadata.get("class_names", [])),
        "test_metrics": metrics,
        "size_bytes": path.stat().st_size,
    }


def list_local_experiments(
    artifacts_dir: str | Path = "artifacts",
    selection: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return local checkpoints ranked with the same policy used by retraining."""
    from src.models.train import DEFAULT_SELECTION, selection_score

    artifacts = Path(artifacts_dir)
    champion_path = artifacts / CHAMPION_FILENAME
    champion: Optional[Dict[str, Any]] = None
    champion_run_name: Optional[str] = None

    if champion_path.exists():
        try:
            champion = _checkpoint_summary(champion_path)
            champion_run_name = champion["run_name"]
            champion["is_champion"] = True
        except Exception as exc:
            champion = {"error": f"Could not read champion checkpoint: {exc}"}

    runs: list[Dict[str, Any]] = []
    if artifacts.exists():
        for path in sorted(artifacts.glob("*.pt")):
            if path.name == CHAMPION_FILENAME:
                continue
            try:
                summary = _checkpoint_summary(path)
            except Exception:
                continue
            summary["is_champion"] = summary["run_name"] == champion_run_name
            summary["selection_score"] = selection_score(summary, selection)
            runs.append(summary)

    runs.sort(key=lambda run: run["selection_score"], reverse=True)
    policy = {**DEFAULT_SELECTION, **(selection or {})}
    return {
        "artifacts_dir": str(artifacts),
        "selection": policy,
        "champion": champion,
        "runs": runs,
    }


def promote_experiment(
    run_name: str,
    artifacts_dir: str | Path = "artifacts",
    config_path: str | Path = "configs/config.yaml",
    register: bool = True,
) -> Dict[str, Any]:
    """Copy a locally trained checkpoint to ``best_model.pt`` and update MLflow.

    Promotion is intentionally explicit: the caller decides which experiment
    should become the champion, while the automatic retraining pipeline keeps
    using the metric-based promotion gate.
    """
    safe_name = run_name.strip()
    if not RUN_NAME_PATTERN.match(safe_name):
        raise ValueError(
            "Invalid run name. Use only letters, digits, dots, dashes, and underscores."
        )

    artifacts = Path(artifacts_dir)
    source = artifacts / f"{safe_name}.pt"
    if not source.exists():
        raise FileNotFoundError(f"Experiment checkpoint not found: {source}")

    summary = _checkpoint_summary(source)
    configured = _configured_classes(config_path)
    if summary["class_names"] and list(summary["class_names"]) != configured:
        raise ValueError(
            "Checkpoint class list does not match configs/config.yaml: "
            f"{summary['class_names']} != {configured}"
        )

    destination = artifacts / CHAMPION_FILENAME
    temp_destination = destination.with_suffix(".pt.tmp")
    shutil.copyfile(source, temp_destination)
    temp_destination.replace(destination)

    registered_version = None
    if register and summary.get("mlflow_run_id"):
        from src.models.train import register_champion_in_mlflow

        registered_version = register_champion_in_mlflow(str(summary["mlflow_run_id"]))

    return {
        **summary,
        "promoted": True,
        "champion_path": str(destination),
        "registered_version": registered_version,
    }

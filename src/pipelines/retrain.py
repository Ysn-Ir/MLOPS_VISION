"""Automated MLOps orchestration: class registration, validation, preprocessing, training, promotion, and hot-reload."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Dict, Optional, Tuple

import yaml


def register_gesture_class(
    class_name: str,
    action_name: str,
    config_path: str | Path = "configs/config.yaml",
    params_path: str | Path = "params.yaml",
) -> Tuple[int, str, str]:
    """Add a new gesture class and action into config.yaml and update params.yaml."""
    normalized_name = class_name.strip().upper().replace(" ", "_")
    if not normalized_name:
        raise ValueError("Class name cannot be empty.")

    cfg_path = Path(config_path)
    prm_path = Path(params_path)

    with open(cfg_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open(prm_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    classes: Dict[int, str] = {int(k): str(v) for k, v in config["classes"].items()}
    for existing_id, existing_name in classes.items():
        if existing_name == normalized_name:
            return existing_id, existing_name, config["actions"].get(existing_name, action_name)

    next_id = (max(classes.keys()) + 1) if classes else 0
    config["classes"][next_id] = normalized_name
    config["actions"][normalized_name] = action_name.strip() or normalized_name.title()
    params["data"]["num_classes"] = len(config["classes"])

    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    with open(prm_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(params, f, sort_keys=False)

    return next_id, normalized_name, config["actions"][normalized_name]


def _read_current_champion(best_model_path: Path) -> Tuple[int, float]:
    """Return (num_classes, f1_macro) of existing best_model.pt, or (0, -1.0) if absent."""
    if not best_model_path.exists():
        return 0, -1.0
    from src.models.classifier import load_checkpoint

    model, meta = load_checkpoint(best_model_path, device="cpu")
    f1 = float(meta.get("test_metrics", {}).get("f1_macro", 0.0))
    return int(model.num_classes), f1


def run_retrain_pipeline(
    config_path: str | Path = "configs/config.yaml",
    params_path: str | Path = "params.yaml",
    tracking_uri: str = "sqlite:///mlflow.db",
    min_f1_to_promote: float = 0.70,
    on_model_promoted: Optional[Callable[[Path], None]] = None,
) -> Dict[str, Any]:
    """Run automated validate -> preprocess -> train -> promotion gate -> reload."""
    from src.data.preprocess import preprocess_dataset
    from src.data.validate import load_raw_csvs, validate_dataframe
    from src.models.train import EXPERIMENTS, register_champion_in_mlflow, select_best_result, selection_score, train_single_run

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    raw_dir = Path(config["paths"]["raw_data_dir"])
    processed_dir = Path(config["paths"]["processed_data_dir"])
    metadata_dir = Path(config["paths"]["metadata_dir"])
    artifacts_dir = Path(config["paths"]["artifacts_dir"])

    classes_cfg = {int(k): v for k, v in config["classes"].items()}
    valid_labels = sorted(classes_cfg.keys())

    # 1. Validate raw data against currently configured classes
    raw_df = load_raw_csvs(raw_dir)
    report = validate_dataframe(raw_df, valid_labels=valid_labels)
    if not report.is_valid:
        raise ValueError(f"Dataset validation failed: {report.errors}")

    # Only include classes that actually have samples in raw_df, while keeping dense 0..N-1 if present
    present_labels = sorted(int(x) for x in raw_df["label"].unique())
    missing_labels = sorted(set(valid_labels) - set(present_labels))
    if missing_labels:
        raise ValueError(
            f"Configured classes {missing_labels} have no recorded samples in {raw_dir}. "
            "Record samples for newly added classes before retraining."
        )

    class_names = [classes_cfg[i] for i in valid_labels]

    # 2. Preprocess and split
    meta = preprocess_dataset(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        metadata_dir=metadata_dir,
        valid_labels=valid_labels,
        train_ratio=params["data"]["train_ratio"],
        val_ratio=params["data"]["val_ratio"],
        test_ratio=params["data"]["test_ratio"],
        translation_norm=params["preprocessing"]["translation_norm"],
        scale_norm=params["preprocessing"]["scale_norm"],
        random_seed=params["data"]["random_seed"],
    )

    # 3. Train EXP-001 .. EXP-004 and select candidate winner
    train_cfg = params["training"]
    selection = train_cfg.get("selection", {})
    results = []
    for exp in EXPERIMENTS:
        res = train_single_run(
            train_csv=processed_dir / "train.csv",
            val_csv=processed_dir / "validation.csv",
            test_csv=processed_dir / "test.csv",
            class_names=class_names,
            hidden_dims=exp["hidden_dims"],
            dropout=exp["dropout"],
            learning_rate=exp["learning_rate"],
            batch_size=train_cfg["batch_size"],
            epochs=train_cfg["epochs"],
            early_stopping_patience=train_cfg["early_stopping_patience"],
            random_seed=train_cfg["random_seed"],
            experiment_name=train_cfg["experiment_name"],
            run_name=exp["name"],
            artifacts_dir=artifacts_dir,
            tracking_uri=tracking_uri,
        )
        res["selection_score"] = selection_score(res, selection)
        results.append(res)

    best = select_best_result(results, selection)
    new_f1 = float(best["test_metrics"]["f1_macro"])
    new_num_classes = len(class_names)

    # 4. Promotion Gate
    best_dst = artifacts_dir / "best_model.pt"
    old_num_classes, old_f1 = _read_current_champion(best_dst)

    if new_num_classes != old_num_classes:
        promoted = new_f1 >= min_f1_to_promote
        reason = (
            f"Class count changed ({old_num_classes} -> {new_num_classes}) and F1={new_f1:.4f} >= {min_f1_to_promote}"
            if promoted
            else f"Rejected: F1={new_f1:.4f} < {min_f1_to_promote}"
        )
    else:
        promoted = new_f1 >= (old_f1 - 0.005) and new_f1 >= min_f1_to_promote
        reason = (
            f"Candidate F1={new_f1:.4f} meets/beats champion F1={old_f1:.4f}"
            if promoted
            else f"Rejected: candidate F1={new_f1:.4f} below champion F1={old_f1:.4f}"
        )

    registered_version = None
    if promoted:
        best_dst.write_bytes(Path(best["checkpoint_path"]).read_bytes())
        registered_version = register_champion_in_mlflow(best["run_id"])
        if on_model_promoted is not None:
            on_model_promoted(best_dst)

    return {
        "promoted": promoted,
        "reason": reason,
        "best_run": best["run_name"],
        "registered_version": registered_version,
        "num_classes": new_num_classes,
        "class_names": class_names,
        "test_metrics": best["test_metrics"],
        "selection": selection,
        "dataset_rows": meta["total_rows"],
    }


class PipelineManager:
    """Thread-safe background runner for automated retraining inside FastAPI."""

    def __init__(
        self,
        config_path: str | Path = "configs/config.yaml",
        params_path: str | Path = "params.yaml",
        on_model_promoted: Optional[Callable[[Path], None]] = None,
        tracking_uri: str = "sqlite:///mlflow.db",
        on_status_change: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.params_path = Path(params_path)
        self.on_model_promoted = on_model_promoted
        self.tracking_uri = tracking_uri
        self.on_status_change = on_status_change
        self._lock = threading.Lock()
        self._status: Dict[str, Any] = {
            "state": "idle",
            "started_at": None,
            "finished_at": None,
            "last_result": None,
            "error": None,
        }

    def _notify_status_change(self) -> None:
        if self.on_status_change is None:
            return
        try:
            self.on_status_change(self.get_status())
        except Exception:
            pass

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def trigger_retrain(self) -> bool:
        """Start retraining in a daemon thread; returns False if already running."""
        with self._lock:
            if self._status["state"] == "running":
                return False
            self._status = {
                "state": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "last_result": None,
                "error": None,
            }

        self._notify_status_change()
        thread = threading.Thread(target=self._run_worker, daemon=True)
        thread.start()
        return True

    def _run_worker(self) -> None:
        result_file: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
                result_file = Path(tmp.name)

            cmd = [
                sys.executable,
                "-m",
                "src.pipelines.retrain",
                "--config",
                str(self.config_path),
                "--params",
                str(self.params_path),
                "--tracking-uri",
                str(self.tracking_uri),
                "--json-out",
                str(result_file),
            ]
            # Run training in a separate OS process so PyTorch/MLflow never block the camera GIL.
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout or f"Exit code {proc.returncode}").strip()
                raise RuntimeError(err_msg[-1000:])

            result = json.loads(result_file.read_text(encoding="utf-8"))

            if result.get("promoted") and self.on_model_promoted is not None:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                best_dst = Path(cfg["paths"]["artifacts_dir"]) / "best_model.pt"
                if best_dst.exists():
                    self.on_model_promoted(best_dst)

            with self._lock:
                self._status["state"] = "completed"
                self._status["finished_at"] = datetime.now(timezone.utc).isoformat()
                self._status["last_result"] = result
        except Exception as exc:
            with self._lock:
                self._status["state"] = "failed"
                self._status["finished_at"] = datetime.now(timezone.utc).isoformat()
                self._status["error"] = str(exc)
        finally:
            if result_file is not None:
                result_file.unlink(missing_ok=True)
            self._notify_status_change()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automated GestureOps retrain pipeline.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON result")
    args = parser.parse_args()

    result = run_retrain_pipeline(
        config_path=args.config,
        params_path=args.params,
        tracking_uri=args.tracking_uri,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()

"""PyTorch MLP training pipeline with MLflow experiment tracking."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yaml

from src.data.validate import FEATURE_COLUMNS
from src.models.classifier import GestureMLP, save_checkpoint, set_seed
from src.models.evaluate import compute_metrics, evaluate_model

EXPERIMENTS: List[Dict[str, Any]] = [
    {"name": "EXP-001", "hidden_dims": [64], "dropout": 0.0, "learning_rate": 0.001},
    {"name": "EXP-002", "hidden_dims": [128, 64], "dropout": 0.0, "learning_rate": 0.001},
    {"name": "EXP-003", "hidden_dims": [256, 128], "dropout": 0.0, "learning_rate": 0.001},
    {"name": "EXP-004", "hidden_dims": [128, 64], "dropout": 0.2, "learning_rate": 0.0005},
]

DEFAULT_SELECTION: Dict[str, Any] = {
    "primary_metric": "f1_macro",
    "tie_breaker": "accuracy",
    "latency_penalty": 0.0,
}


def selection_score(result: Dict[str, Any], selection: Optional[Dict[str, Any]] = None) -> float:
    """Rank a run by the configured primary metric, tie-breaker, and latency penalty."""
    policy = {**DEFAULT_SELECTION, **(selection or {})}
    metrics = result.get("test_metrics", {})
    primary = float(metrics.get(policy["primary_metric"], 0.0))
    tie_breaker = float(metrics.get(policy["tie_breaker"], 0.0))
    latency_ms = float(metrics.get("inference_latency_ms", 0.0))
    return primary + 1e-4 * tie_breaker - float(policy["latency_penalty"]) * latency_ms


def select_best_result(
    results: Sequence[Dict[str, Any]],
    selection: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return the highest-scoring experiment according to the selection policy."""
    if not results:
        raise ValueError("No experiment results to select from.")
    return max(results, key=lambda result: selection_score(result, selection))


def load_split_csv(csv_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load normalized feature matrix X and integer labels y from a processed CSV."""
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int64)
    return X, y


def train_single_run(
    train_csv: str | Path,
    val_csv: str | Path,
    test_csv: str | Path,
    class_names: Sequence[str],
    hidden_dims: Sequence[int] = (128, 64),
    dropout: float = 0.2,
    learning_rate: float = 0.001,
    batch_size: int = 32,
    epochs: int = 50,
    early_stopping_patience: int = 8,
    random_seed: int = 42,
    experiment_name: str = "gestureops-mlp",
    run_name: str = "EXP-002",
    artifacts_dir: str | Path = "artifacts",
    tracking_uri: str = "sqlite:///mlflow.db",
) -> Dict[str, Any]:
    """Train a GestureMLP model, evaluate it, and log everything to MLflow."""
    set_seed(random_seed)

    X_train, y_train = load_split_csv(train_csv)
    X_val, y_val = load_split_csv(val_csv)
    X_test, y_test = load_split_csv(test_csv)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = GestureMLP(
        input_dim=X_train.shape[1],
        hidden_dims=list(hidden_dims),
        num_classes=len(class_names),
        dropout=dropout,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0

    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    start_time = time.perf_counter()

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "run_name": run_name,
                "hidden_dims": str(list(hidden_dims)),
                "dropout": dropout,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "epochs": epochs,
                "early_stopping_patience": early_stopping_patience,
                "random_seed": random_seed,
                "train_samples": len(X_train),
                "val_samples": len(X_val),
                "test_samples": len(X_test),
            }
        )

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * len(batch_x)

            train_loss = epoch_loss / max(len(X_train), 1)

            model.eval()
            with torch.no_grad():
                val_logits = model(X_val_t)
                val_loss = float(criterion(val_logits, y_val_t).item())
                val_preds = torch.argmax(val_logits, dim=1).cpu().numpy()
                val_metrics = compute_metrics(y_val, val_preds)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_f1_macro": val_metrics["f1_macro"],
                },
                step=epoch,
            )

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    break

        train_duration_s = time.perf_counter() - start_time
        model.load_state_dict(best_state)

        eval_result = evaluate_model(
            model=model,
            X_test=X_test,
            y_test=y_test,
            class_names=class_names,
            output_dir=artifacts_dir,
            cm_filename=f"confusion_matrix_{run_name}.png",
        )
        test_metrics = eval_result["metrics"]
        test_metrics["train_duration_s"] = float(train_duration_s)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_artifact(eval_result["confusion_matrix_path"])

        ckpt_path = save_checkpoint(
            model=model,
            path=Path(artifacts_dir) / f"{run_name}.pt",
            metadata={
                "run_name": run_name,
                "mlflow_run_id": run.info.run_id,
                "class_names": list(class_names),
                "test_metrics": test_metrics,
            },
        )
        mlflow.log_artifact(str(ckpt_path))
        mlflow.pytorch.log_model(
            model,
            name="gesture_classifier",
            serialization_format="pickle",
            input_example=X_train[:1],
        )

        return {
            "run_name": run_name,
            "run_id": run.info.run_id,
            "checkpoint_path": str(ckpt_path),
            "test_metrics": test_metrics,
        }


def register_champion_in_mlflow(
    run_id: str,
    model_name: str = "GestureOpsClassifier",
    alias: str = "champion",
) -> Optional[str]:
    """Register an MLflow run model and assign the champion alias."""
    try:
        client = mlflow.MlflowClient()
        model_uri = f"runs:/{run_id}/gesture_classifier"
        reg = mlflow.register_model(model_uri=model_uri, name=model_name)
        client.set_registered_model_alias(
            name=model_name,
            alias=alias,
            version=reg.version,
        )
        return str(reg.version)
    except Exception as exc:
        print(f"Warning: could not register model in MLflow Registry: {exc}")
        return None


def run_experiment_suite(config_path: str = "configs/config.yaml", params_path: str = "params.yaml") -> List[Dict[str, Any]]:
    """Run EXP-001 through EXP-004 and promote the highest-F1 model to best_model.pt."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    processed_dir = Path(config["paths"]["processed_data_dir"])
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    classes = config["classes"]
    class_names = [classes[i] for i in sorted(classes.keys())]
    train_cfg = params["training"]
    selection = train_cfg.get("selection", {})

    results: List[Dict[str, Any]] = []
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
        )
        res["selection_score"] = selection_score(res, selection)
        results.append(res)
        print(
            f"[{res['run_name']}] acc={res['test_metrics']['accuracy']:.4f} "
            f"f1={res['test_metrics']['f1_macro']:.4f} "
            f"lat={res['test_metrics']['inference_latency_ms']:.3f}ms "
            f"score={res['selection_score']:.5f}"
        )

    best = select_best_result(results, selection)
    best_src = Path(best["checkpoint_path"])
    best_dst = artifacts_dir / "best_model.pt"
    best_dst.write_bytes(best_src.read_bytes())
    print(f"Best model: {best['run_name']} -> copied to {best_dst}")

    version = register_champion_in_mlflow(best["run_id"])
    if version is not None:
        print(f"Registered GestureOpsClassifier v{version} with alias 'champion'")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GestureOps MLP models with MLflow.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--all-experiments", action="store_true", help="Run EXP-001 through EXP-004")
    args = parser.parse_args()

    if args.all_experiments:
        run_experiment_suite(args.config, args.params)
        return

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open(args.params, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    processed_dir = Path(config["paths"]["processed_data_dir"])
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    classes = config["classes"]
    class_names = [classes[i] for i in sorted(classes.keys())]
    t = params["training"]

    res = train_single_run(
        train_csv=processed_dir / "train.csv",
        val_csv=processed_dir / "validation.csv",
        test_csv=processed_dir / "test.csv",
        class_names=class_names,
        hidden_dims=t["hidden_dims"],
        dropout=t["dropout"],
        learning_rate=t["learning_rate"],
        batch_size=t["batch_size"],
        epochs=t["epochs"],
        early_stopping_patience=t["early_stopping_patience"],
        random_seed=t["random_seed"],
        experiment_name=t["experiment_name"],
        run_name="default",
        artifacts_dir=artifacts_dir,
    )
    best_dst = artifacts_dir / "best_model.pt"
    best_dst.write_bytes(Path(res["checkpoint_path"]).read_bytes())
    print(f"Training complete: {res['test_metrics']} -> saved to {best_dst}")


if __name__ == "__main__":
    main()

"""Model evaluation metrics, confusion matrix plotting, and latency benchmarking."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch

from src.models.classifier import GestureMLP


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute classification accuracy and macro precision/recall/F1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    output_path: str | Path,
) -> Path:
    """Render and save a labeled confusion matrix PNG."""
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="GestureOps Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


@torch.no_grad()
def benchmark_latency_ms(
    model: GestureMLP,
    input_dim: int = 63,
    runs: int = 200,
) -> float:
    """Measure average single-sample CPU inference latency in milliseconds."""
    model.eval()
    sample = torch.randn(1, input_dim, dtype=torch.float32)

    # Warm-up
    for _ in range(20):
        _ = model(sample)

    start = time.perf_counter()
    for _ in range(runs):
        _ = model(sample)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return float(elapsed_ms / runs)


@torch.no_grad()
def evaluate_model(
    model: GestureMLP,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Sequence[str],
    output_dir: str | Path = "artifacts",
    cm_filename: str = "confusion_matrix.png",
) -> Dict[str, Any]:
    """Run evaluation on test data, save confusion matrix, and measure latency."""
    model.eval()
    inputs = torch.tensor(X_test, dtype=torch.float32)
    logits = model(inputs)
    y_pred = torch.argmax(logits, dim=1).cpu().numpy()

    metrics = compute_metrics(y_test, y_pred)
    metrics["inference_latency_ms"] = benchmark_latency_ms(model, input_dim=model.input_dim)

    cm_path = save_confusion_matrix(
        y_true=y_test,
        y_pred=y_pred,
        class_names=class_names,
        output_path=Path(output_dir) / cm_filename,
    )

    return {
        "metrics": metrics,
        "confusion_matrix_path": str(cm_path),
    }

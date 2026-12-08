"""PyTorch MLP gesture classifier and checkpoint utilities."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GestureMLP(nn.Module):
    """Multi-Layer Perceptron for 63-D hand landmark classification."""

    def __init__(
        self,
        input_dim: int = 63,
        hidden_dims: Sequence[int] = (128, 64),
        num_classes: int = 6,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.num_classes = num_classes
        self.dropout = dropout

        layers: list[nn.Module] = []
        in_features = input_dim
        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            in_features = hidden_dim

        layers.append(nn.Linear(in_features, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits of shape (batch_size, num_classes)."""
        return self.network(x)


def save_checkpoint(
    model: GestureMLP,
    path: str | Path,
    metadata: Dict[str, Any] | None = None,
) -> Path:
    """Save model weights together with architecture config and metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "config": {
            "input_dim": model.input_dim,
            "hidden_dims": model.hidden_dims,
            "num_classes": model.num_classes,
            "dropout": model.dropout,
        },
        "metadata": metadata or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str = "cpu",
) -> Tuple[GestureMLP, Dict[str, Any]]:
    """Load a GestureMLP checkpoint and its metadata in eval mode."""
    payload = torch.load(path, map_location=device, weights_only=True)
    cfg = payload["config"]
    model = GestureMLP(
        input_dim=cfg["input_dim"],
        hidden_dims=cfg["hidden_dims"],
        num_classes=cfg["num_classes"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload.get("metadata", {})

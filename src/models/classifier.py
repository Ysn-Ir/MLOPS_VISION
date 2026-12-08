"""PyTorch MLP gesture classifier with geometric landmark features."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

FINGERTIP_INDICES = (4, 8, 12, 16, 20)
PALM_ANCHOR_INDICES = (0, 5, 9, 13, 17)
PAIRWISE_FINGERTIP_PAIRS = tuple(
    (FINGERTIP_INDICES[i], FINGERTIP_INDICES[j])
    for i in range(len(FINGERTIP_INDICES))
    for j in range(i + 1, len(FINGERTIP_INDICES))
)


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LandmarkFeatureExtractor(nn.Module):
    """Expand 63 normalized landmark coords with invariant geometric distances.

    Produces 98 features:
      - 63 normalized (x, y, z) coordinates
      - 20 distances from wrist (0) to landmarks (1..20)
      - 5 distances from palm center to each fingertip
      - 10 pairwise distances between all 5 fingertips
    """

    OUTPUT_DIM = 63 + 20 + 5 + 10

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pts = x.view(x.shape[0], 21, 3)

        # Wrist-to-landmark distances (20)
        wrist = pts[:, 0:1, :]
        wrist_dists = torch.linalg.norm(pts[:, 1:, :] - wrist, dim=-1)

        # Palm center to fingertip distances (5)
        palm_center = pts[:, PALM_ANCHOR_INDICES, :].mean(dim=1, keepdim=True)
        tips = pts[:, FINGERTIP_INDICES, :]
        palm_tip_dists = torch.linalg.norm(tips - palm_center, dim=-1)

        # Pairwise fingertip distances (10)
        pair_dists = torch.stack(
            [torch.linalg.norm(pts[:, i, :] - pts[:, j, :], dim=-1) for i, j in PAIRWISE_FINGERTIP_PAIRS],
            dim=-1,
        )

        return torch.cat([x, wrist_dists, palm_tip_dists, pair_dists], dim=-1)


class GestureMLP(nn.Module):
    """Multi-Layer Perceptron for 63-D hand landmark classification."""

    def __init__(
        self,
        input_dim: int = 63,
        hidden_dims: Sequence[int] = (128, 64),
        num_classes: int = 6,
        dropout: float = 0.2,
        use_geometric_features: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.num_classes = num_classes
        self.dropout = dropout
        self.use_geometric_features = use_geometric_features and (input_dim == 63)

        self.feature_extractor = (
            LandmarkFeatureExtractor() if self.use_geometric_features else nn.Identity()
        )
        in_features = (
            LandmarkFeatureExtractor.OUTPUT_DIM if self.use_geometric_features else input_dim
        )

        layers: list[nn.Module] = []
        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            in_features = hidden_dim

        layers.append(nn.Linear(in_features, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits of shape (batch_size, num_classes)."""
        features = self.feature_extractor(x)
        return self.network(features)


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
            "use_geometric_features": model.use_geometric_features,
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
        use_geometric_features=cfg.get("use_geometric_features", False),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload.get("metadata", {})

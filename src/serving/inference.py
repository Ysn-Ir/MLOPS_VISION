"""Model loading and thread-safe CPU inference service for GestureOps."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from src.models.classifier import GestureMLP, load_checkpoint
from src.monitoring.monitor import InferenceLogger
from src.vision.landmarks import NUM_FEATURES, normalize_landmarks, validate_landmarks

DEFAULT_CLASSES: List[str] = [
    "OPEN_PALM",
    "FIST",
    "THUMBS_UP",
    "VICTORY",
    "OK",
    "POINTING",
    "THUMBS_DOWN",
    "CALL_ME",
    "ROCK",
    "THREE",
    "FOUR",
    "MUTE",
]


class GestureInferenceService:
    """Wraps a trained GestureMLP model for thread-safe, low-latency CPU inference."""

    def __init__(
        self,
        model_path: str | Path = "artifacts/best_model.pt",
        device: str = "cpu",
        logger: Optional[InferenceLogger] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.logger = logger
        self._lock = threading.RLock()

        self.model: Optional[GestureMLP] = None
        self.metadata: Dict[str, Any] = {}
        self.class_names: List[str] = list(DEFAULT_CLASSES)

        self.total_requests: int = 0
        self.total_latency_ms: float = 0.0
        self.prediction_counts: Dict[str, int] = {name: 0 for name in self.class_names}

        if self.model_path.exists():
            self.load(self.model_path)

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self.model is not None

    def load(self, model_path: str | Path) -> None:
        """Load or hot-reload model checkpoint from disk atomically."""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {path}")

        model, metadata = load_checkpoint(path, device=self.device)
        new_classes = (
            list(metadata["class_names"])
            if metadata.get("class_names")
            else list(DEFAULT_CLASSES)
        )

        with self._lock:
            self.model_path = path
            self.model = model
            self.metadata = metadata
            self.class_names = new_classes
            self.prediction_counts = {
                name: self.prediction_counts.get(name, 0) for name in new_classes
            }

    @torch.no_grad()
    def predict(
        self,
        landmarks: Sequence[float],
        normalize: bool = True,
        log_event: bool = True,
    ) -> Dict[str, Any]:
        """Classify a 63-D hand landmark vector."""
        if normalize:
            features = normalize_landmarks(landmarks)
        else:
            features = validate_landmarks(landmarks).reshape(NUM_FEATURES)

        tensor = torch.from_numpy(features).unsqueeze(0).to(self.device)

        with self._lock:
            if self.model is None:
                raise RuntimeError("Model is not loaded.")

            model = self.model
            class_names = list(self.class_names)
            model_version = str(self.metadata.get("run_name", "1"))

            start = time.perf_counter()
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
            gesture = class_names[best_idx]
            confidence = float(probs[best_idx])

            self.total_requests += 1
            self.total_latency_ms += elapsed_ms
            self.prediction_counts[gesture] = self.prediction_counts.get(gesture, 0) + 1

        if log_event and self.logger is not None:
            self.logger.log(
                features=features.tolist(),
                predicted_gesture=gesture,
                confidence=confidence,
                inference_time_ms=round(elapsed_ms, 3),
            )

        return {
            "gesture": gesture,
            "confidence": confidence,
            "probabilities": {name: float(p) for name, p in zip(class_names, probs)},
            "model_version": model_version,
            "inference_time_ms": round(elapsed_ms, 3),
        }

    def get_model_info(self) -> Dict[str, Any]:
        """Return metadata about the currently loaded model."""
        with self._lock:
            if self.model is None:
                raise RuntimeError("Model is not loaded.")

            return {
                "model_path": str(self.model_path),
                "model_version": str(self.metadata.get("run_name", "1")),
                "mlflow_run_id": self.metadata.get("mlflow_run_id"),
                "input_dim": self.model.input_dim,
                "hidden_dims": list(self.model.hidden_dims),
                "num_classes": self.model.num_classes,
                "class_names": list(self.class_names),
                "test_metrics": dict(self.metadata.get("test_metrics", {})),
            }

    def get_metrics(self) -> Dict[str, Any]:
        """Return cumulative serving metrics."""
        with self._lock:
            avg_latency = (
                self.total_latency_ms / self.total_requests if self.total_requests > 0 else 0.0
            )
            return {
                "total_requests": self.total_requests,
                "avg_inference_time_ms": round(avg_latency, 3),
                "prediction_counts": dict(self.prediction_counts),
            }

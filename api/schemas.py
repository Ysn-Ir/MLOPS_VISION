"""Pydantic request and response schemas for the GestureOps FastAPI service."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Input payload containing 63 hand landmark coordinates."""

    landmarks: List[float] = Field(..., min_length=63, max_length=63)
    normalize: bool = Field(
        default=True,
        description="Apply wrist-origin translation and scale normalization before inference.",
    )

    @field_validator("landmarks")
    @classmethod
    def check_finite(cls, values: List[float]) -> List[float]:
        if not all(math.isfinite(v) for v in values):
            raise ValueError("All landmark values must be finite numbers.")
        return values


class PredictResponse(BaseModel):
    """Prediction output returned by POST /predict."""

    gesture: str
    confidence: float
    probabilities: Dict[str, float]
    model_version: str
    inference_time_ms: float


class HealthResponse(BaseModel):
    """Service health status."""

    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Deployed model architecture and metadata."""

    model_path: str
    model_version: str
    mlflow_run_id: Optional[str] = None
    input_dim: int
    hidden_dims: List[int]
    num_classes: int
    class_names: List[str]
    test_metrics: Dict[str, Any] = Field(default_factory=dict)


class MetricsResponse(BaseModel):
    """Cumulative inference metrics."""

    total_requests: int
    avg_inference_time_ms: float
    prediction_counts: Dict[str, int]

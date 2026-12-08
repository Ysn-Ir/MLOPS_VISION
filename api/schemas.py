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


class CameraStartRequest(BaseModel):
    """Request to start the server-side webcam capture stream."""

    camera_index: Optional[int] = Field(default=None, ge=0)


class CameraStatusResponse(BaseModel):
    """Live webcam stream and recording status."""

    running: bool
    camera_index: int
    gesture: str
    confidence: float
    action: str
    fps: float
    recording: bool
    recording_label: int
    recording_session_id: Optional[str] = None
    recorded_count: int
    last_error: Optional[str] = None


class RecordStartRequest(BaseModel):
    """Request to start recording labeled landmarks from the live camera stream."""

    label: int = Field(..., ge=0)
    session_id: Optional[str] = None
    new_session: bool = False


class DatasetSummaryResponse(BaseModel):
    """Summary of raw dataset coverage across configured classes."""

    total_rows: int
    num_sessions: int
    class_counts: Dict[int, int]
    missing_classes: List[int]


class AddClassRequest(BaseModel):
    """Request to register a new gesture class and action."""

    name: str = Field(..., min_length=1, max_length=40)
    action: str = Field(..., min_length=1, max_length=40)


class AddClassResponse(BaseModel):
    """Response confirming newly registered gesture class."""

    id: int
    name: str
    action: str


class ClassesResponse(BaseModel):
    """Configured gesture classes and application actions."""

    classes: Dict[int, str]
    actions: Dict[str, str]


class PipelineStatusResponse(BaseModel):
    """Status of the automated MLOps retrain pipeline."""

    state: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    last_result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

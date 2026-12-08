"""FastAPI inference server for GestureOps."""

from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, HTTPException

from api.schemas import (
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from src.monitoring.monitor import InferenceLogger
from src.serving.inference import GestureInferenceService


def create_app(service: Optional[GestureInferenceService] = None) -> FastAPI:
    """Create and configure the GestureOps FastAPI application."""
    model_path = os.getenv("GESTUREOPS_MODEL_PATH", "artifacts/best_model.pt")
    log_path = os.getenv("GESTUREOPS_INFERENCE_LOG", "artifacts/inference_log.csv")
    inference_service = service or GestureInferenceService(
        model_path=model_path,
        logger=InferenceLogger(log_path=log_path),
    )

    app = FastAPI(
        title="GestureOps Inference API",
        version="0.1.0",
        description="Real-time 63-D hand landmark gesture classification service.",
    )
    app.state.service = inference_service

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=app.state.service.is_loaded,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        if not app.state.service.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="Model is not loaded. Train a model first to generate artifacts/best_model.pt.",
            )
        result = app.state.service.predict(
            landmarks=request.landmarks,
            normalize=request.normalize,
        )
        return PredictResponse(**result)

    @app.get("/model/info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        if not app.state.service.is_loaded:
            raise HTTPException(status_code=503, detail="Model is not loaded.")
        return ModelInfoResponse(**app.state.service.get_model_info())

    @app.get("/metrics", response_model=MetricsResponse)
    def metrics() -> MetricsResponse:
        return MetricsResponse(**app.state.service.get_metrics())

    return app


app = create_app()

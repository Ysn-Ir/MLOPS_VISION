"""FastAPI inference, camera streaming, and automated MLOps server for GestureOps."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
import pandas as pd
import yaml

from api.schemas import (
    AddClassRequest,
    AddClassResponse,
    CameraStartRequest,
    CameraStatusResponse,
    ClassesResponse,
    DatasetSummaryResponse,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    PipelineStatusResponse,
    PredictRequest,
    PredictResponse,
    RecordStartRequest,
)
from src.data.validate import load_raw_csvs
from src.monitoring.monitor import (
    InferenceLogger,
    compute_basic_drift_summary,
    generate_evidently_report,
)
from src.pipelines.retrain import PipelineManager, register_gesture_class
from src.serving.camera_service import CameraStreamService
from src.serving.inference import GestureInferenceService

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    service: Optional[GestureInferenceService] = None,
    config_path: str | Path = "configs/config.yaml",
    params_path: str | Path = "params.yaml",
) -> FastAPI:
    """Create and configure the GestureOps FastAPI application."""
    cfg_path = Path(config_path)
    prm_path = Path(params_path)
    model_path = os.getenv("GESTUREOPS_MODEL_PATH", "artifacts/best_model.pt")
    log_path = os.getenv("GESTUREOPS_INFERENCE_LOG", "artifacts/inference_log.csv")
    tracking_uri = os.getenv("GESTUREOPS_TRACKING_URI", "sqlite:///mlflow.db")

    inference_service = service or GestureInferenceService(
        model_path=model_path,
        logger=InferenceLogger(log_path=log_path),
    )
    camera_service = CameraStreamService(
        inference_service=inference_service,
        config_path=cfg_path,
    )
    pipeline_manager = PipelineManager(
        config_path=cfg_path,
        params_path=prm_path,
        on_model_promoted=lambda promoted_path: inference_service.load(promoted_path),
        tracking_uri=tracking_uri,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        camera_service.stop()

    app = FastAPI(
        title="GestureOps Studio & MLOps API",
        version="0.2.0",
        description="Real-time webcam gesture recognition, class collection, and automated retraining API.",
        lifespan=lifespan,
    )
    app.state.service = inference_service
    app.state.camera_service = camera_service
    app.state.pipeline_manager = pipeline_manager
    app.state.config_path = cfg_path
    app.state.params_path = prm_path

    @app.get("/", include_in_schema=False)
    def studio_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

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

    @app.get("/classes", response_model=ClassesResponse)
    def list_classes() -> ClassesResponse:
        with open(app.state.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return ClassesResponse(
            classes={int(k): v for k, v in cfg["classes"].items()},
            actions=dict(cfg["actions"]),
        )

    @app.post("/classes", response_model=AddClassResponse)
    def add_class(request: AddClassRequest) -> AddClassResponse:
        try:
            class_id, name, action = register_gesture_class(
                class_name=request.name,
                action_name=request.action,
                config_path=app.state.config_path,
                params_path=app.state.params_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return AddClassResponse(id=class_id, name=name, action=action)

    @app.get("/camera/status", response_model=CameraStatusResponse)
    def camera_status() -> CameraStatusResponse:
        return CameraStatusResponse(**app.state.camera_service.get_status())

    @app.post("/camera/start", response_model=CameraStatusResponse)
    def camera_start(request: CameraStartRequest | None = None) -> CameraStatusResponse:
        idx = request.camera_index if request else None
        return CameraStatusResponse(**app.state.camera_service.start(camera_index=idx))

    @app.post("/camera/stop", response_model=CameraStatusResponse)
    def camera_stop() -> CameraStatusResponse:
        return CameraStatusResponse(**app.state.camera_service.stop())

    @app.get("/video_feed")
    def video_feed() -> StreamingResponse:
        return StreamingResponse(
            app.state.camera_service.frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @app.post("/collect/start", response_model=CameraStatusResponse)
    def collect_start(request: RecordStartRequest) -> CameraStatusResponse:
        try:
            status = app.state.camera_service.start_recording(
                label=request.label,
                session_id=request.session_id,
                new_session=request.new_session,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return CameraStatusResponse(**status)

    @app.post("/collect/stop", response_model=CameraStatusResponse)
    def collect_stop() -> CameraStatusResponse:
        return CameraStatusResponse(**app.state.camera_service.stop_recording())

    @app.get("/datasets/summary", response_model=DatasetSummaryResponse)
    def datasets_summary() -> DatasetSummaryResponse:
        with open(app.state.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        raw_dir = Path(cfg["paths"]["raw_data_dir"])
        configured_ids = sorted(int(k) for k in cfg["classes"].keys())
        try:
            df = load_raw_csvs(raw_dir)
        except FileNotFoundError:
            return DatasetSummaryResponse(
                total_rows=0,
                num_sessions=0,
                class_counts={cid: 0 for cid in configured_ids},
                missing_classes=configured_ids,
            )

        counts_raw = df["label"].dropna().astype(int).value_counts().to_dict()
        class_counts = {cid: int(counts_raw.get(cid, 0)) for cid in configured_ids}
        missing = [cid for cid, cnt in class_counts.items() if cnt == 0]
        return DatasetSummaryResponse(
            total_rows=int(len(df)),
            num_sessions=int(df["session_id"].nunique()),
            class_counts=class_counts,
            missing_classes=missing,
        )

    @app.post("/pipeline/retrain", response_model=PipelineStatusResponse)
    def pipeline_retrain() -> PipelineStatusResponse:
        started = app.state.pipeline_manager.trigger_retrain()
        status = app.state.pipeline_manager.get_status()
        if not started and status["state"] == "running":
            return PipelineStatusResponse(**status)
        return PipelineStatusResponse(**status)

    @app.get("/pipeline/status", response_model=PipelineStatusResponse)
    def pipeline_status() -> PipelineStatusResponse:
        return PipelineStatusResponse(**app.state.pipeline_manager.get_status())

    @app.get("/monitoring/drift")
    def monitoring_drift() -> Dict[str, Any]:
        with open(app.state.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        train_csv = Path(cfg["paths"]["processed_data_dir"]) / "train.csv"
        log_csv = Path(log_path)
        if not train_csv.exists() or not log_csv.exists():
            return {"status": "waiting_for_data", "train_csv_exists": train_csv.exists(), "log_exists": log_csv.exists()}
        ref_df = pd.read_csv(train_csv)
        cur_df = pd.read_csv(log_csv)
        if len(cur_df) == 0:
            return {"status": "no_inference_events_logged"}
        return compute_basic_drift_summary(ref_df, cur_df)

    @app.post("/monitoring/report")
    def build_monitoring_report() -> Dict[str, Any]:
        with open(app.state.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        train_csv = Path(cfg["paths"]["processed_data_dir"]) / "train.csv"
        report_path = Path(cfg["paths"]["artifacts_dir"]) / "drift_report.html"
        log_csv = Path(log_path)
        if not train_csv.exists() or not log_csv.exists():
            raise HTTPException(
                status_code=400,
                detail="Both data/processed/train.csv and artifacts/inference_log.csv are required.",
            )
        out = generate_evidently_report(train_csv, log_csv, report_path)
        return {"status": "generated", "report_url": "/monitoring/report", "path": str(out)}

    @app.get("/monitoring/report", include_in_schema=False)
    def view_monitoring_report() -> FileResponse:
        with open(app.state.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        report_path = Path(cfg["paths"]["artifacts_dir"]) / "drift_report.html"
        if not report_path.exists():
            raise HTTPException(status_code=404, detail="Drift report not generated yet. Call POST /monitoring/report.")
        return FileResponse(report_path)

    @app.post("/pipeline/retrain-if-drifted")
    def retrain_if_drifted(
        max_drifted_features: int = 5,
        min_avg_confidence: float = 0.70,
    ) -> Dict[str, Any]:
        drift = monitoring_drift()
        if drift.get("status") in ("waiting_for_data", "no_inference_events_logged"):
            return {"triggered": False, "reason": drift["status"], "drift": drift}

        drifted_count = int(drift.get("drifted_feature_count", 0))
        avg_conf = float(drift.get("avg_confidence", 1.0))
        should_retrain = drifted_count >= max_drifted_features or avg_conf < min_avg_confidence
        if not should_retrain:
            return {
                "triggered": False,
                "reason": f"Healthy (drifted={drifted_count} < {max_drifted_features}, avg_conf={avg_conf:.3f} >= {min_avg_confidence})",
                "drift": drift,
            }
        started = app.state.pipeline_manager.trigger_retrain()
        return {
            "triggered": True,
            "started": started,
            "reason": f"Drift threshold exceeded (drifted={drifted_count}, avg_conf={avg_conf:.3f})",
            "drift": drift,
            "pipeline_status": app.state.pipeline_manager.get_status(),
        }

    return app


app = create_app()

"""FastAPI inference, camera streaming, and automated MLOps server for GestureOps."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Response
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
from src.monitoring.metrics import PROMETHEUS_CONTENT_TYPE, ServingMetrics
from src.monitoring.scheduler import DriftMonitor
from src.pipelines.promote import list_local_experiments, promote_experiment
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
    drift_interval = int(os.getenv("GESTUREOPS_DRIFT_INTERVAL_SECONDS", "0"))
    auto_retrain = os.getenv("GESTUREOPS_AUTO_RETRAIN", "false").strip().lower() in {"1", "true", "yes", "on"}
    max_drifted_features = int(os.getenv("GESTUREOPS_MAX_DRIFTED_FEATURES", "5"))
    min_avg_confidence = float(os.getenv("GESTUREOPS_MIN_AVG_CONFIDENCE", "0.70"))
    retrain_cooldown = float(os.getenv("GESTUREOPS_RETRAIN_COOLDOWN_SECONDS", "3600"))

    serving_metrics = ServingMetrics()
    inference_service = service or GestureInferenceService(
        model_path=model_path,
        logger=InferenceLogger(log_path=log_path),
    )
    camera_service = CameraStreamService(
        inference_service=inference_service,
        config_path=cfg_path,
    )

    def refresh_model_metrics() -> None:
        if not inference_service.is_loaded:
            serving_metrics.set_model(False)
            return
        info = inference_service.get_model_info()
        serving_metrics.set_model(
            True,
            version=str(info.get("model_version", "unknown")),
            num_classes=int(info.get("num_classes", 0)),
        )

    def on_model_promoted(promoted_path: Path) -> None:
        inference_service.load(promoted_path)
        refresh_model_metrics()
        serving_metrics.record_promotion(time.time())

    def on_pipeline_status(status: Dict[str, Any]) -> None:
        state = str(status.get("state", "unknown"))
        if state in {"running", "completed", "failed"}:
            serving_metrics.record_retrain(state, time.time())

    pipeline_manager = PipelineManager(
        config_path=cfg_path,
        params_path=prm_path,
        on_model_promoted=on_model_promoted,
        tracking_uri=tracking_uri,
        on_status_change=on_pipeline_status,
    )

    def on_drift_summary(summary: Dict[str, Any]) -> None:
        status = str(summary.get("status", "unknown"))
        if "drifted_feature_count" in summary:
            serving_metrics.record_drift(summary, status, time.time())
        else:
            serving_metrics.record_drift_unavailable(status, time.time())

    drift_monitor = DriftMonitor(
        config_path=cfg_path,
        log_path=log_path,
        trigger_retrain=pipeline_manager.trigger_retrain,
        get_pipeline_status=pipeline_manager.get_status,
        on_summary=on_drift_summary,
        interval_seconds=drift_interval,
        auto_retrain=auto_retrain,
        max_drifted_features=max_drifted_features,
        min_avg_confidence=min_avg_confidence,
        retrain_cooldown_seconds=retrain_cooldown,
    )
    refresh_model_metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        drift_monitor.start()
        try:
            yield
        finally:
            drift_monitor.stop()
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
    app.state.drift_monitor = drift_monitor
    app.state.serving_metrics = serving_metrics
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
        try:
            result = app.state.service.predict(
                landmarks=request.landmarks,
                normalize=request.normalize,
            )
        except Exception as exc:
            app.state.serving_metrics.record_prediction_error(type(exc).__name__)
            raise
        app.state.serving_metrics.record_prediction(
            gesture=str(result["gesture"]),
            latency_ms=float(result["inference_time_ms"]),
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

    @app.get("/metrics/prometheus", include_in_schema=False)
    def prometheus_metrics() -> Response:
        refresh_model_metrics()
        return Response(
            content=app.state.serving_metrics.render(),
            media_type=PROMETHEUS_CONTENT_TYPE,
        )

    @app.get("/experiments")
    def experiments() -> Dict[str, Any]:
        with open(app.state.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        with open(app.state.params_path, "r", encoding="utf-8") as f:
            params = yaml.safe_load(f)
        artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
        selection = params.get("training", {}).get("selection", {})
        return list_local_experiments(artifacts_dir=artifacts_dir, selection=selection)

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
        # Pause active recording so raw CSV files are flushed cleanly before training.
        if app.state.camera_service.get_status()["recording"]:
            app.state.camera_service.stop_recording()
        started = app.state.pipeline_manager.trigger_retrain()
        status = app.state.pipeline_manager.get_status()
        if not started and status["state"] == "running":
            return PipelineStatusResponse(**status)
        return PipelineStatusResponse(**status)

    @app.get("/pipeline/status", response_model=PipelineStatusResponse)
    def pipeline_status() -> PipelineStatusResponse:
        return PipelineStatusResponse(**app.state.pipeline_manager.get_status())

    @app.post("/pipeline/promote/{run_name}")
    def pipeline_promote(run_name: str) -> Dict[str, Any]:
        with open(app.state.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
        try:
            result = promote_experiment(
                run_name=run_name,
                artifacts_dir=artifacts_dir,
                config_path=app.state.config_path,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        app.state.service.load(result["champion_path"])
        refresh_model_metrics()
        app.state.serving_metrics.record_promotion(time.time())
        return result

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
        summary = compute_basic_drift_summary(ref_df, cur_df)
        app.state.serving_metrics.record_drift(summary, "on_demand", time.time())
        return summary

    @app.get("/monitoring/status")
    def monitoring_status() -> Dict[str, Any]:
        return {
            "drift_monitor": app.state.drift_monitor.get_status(),
            "pipeline": app.state.pipeline_manager.get_status(),
            "model_loaded": app.state.service.is_loaded,
        }

    @app.post("/monitoring/auto-retrain")
    def monitoring_auto_retrain(enabled: bool) -> Dict[str, Any]:
        app.state.drift_monitor.set_auto_retrain(enabled)
        return {
            "auto_retrain": app.state.drift_monitor.auto_retrain,
            "drift_monitor": app.state.drift_monitor.get_status(),
        }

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

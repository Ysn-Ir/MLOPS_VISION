"""Integration tests for the GestureOps FastAPI endpoints."""

from fastapi.testclient import TestClient
import numpy as np
import yaml

from api.main import create_app
from src.models.classifier import GestureMLP, save_checkpoint
from src.monitoring.monitor import InferenceLogger
from src.serving.inference import DEFAULT_CLASSES, GestureInferenceService


def _build_test_client(tmp_path) -> TestClient:
    cfg = {
        "project": {"name": "GestureOps", "version": "0.1.0"},
        "classes": {i: name for i, name in enumerate(DEFAULT_CLASSES)},
        "actions": {name: name.title() for name in DEFAULT_CLASSES},
        "camera": {"device_index": 0, "width": 640, "height": 480, "fps": 30, "flip_horizontal": True},
        "mediapipe": {"model_path": "artifacts/hand_landmarker.task", "max_num_hands": 1, "min_detection_confidence": 0.7, "min_tracking_confidence": 0.5},
        "paths": {
            "raw_data_dir": str(tmp_path / "raw"),
            "processed_data_dir": str(tmp_path / "processed"),
            "metadata_dir": str(tmp_path / "metadata"),
            "artifacts_dir": str(tmp_path / "artifacts"),
        },
        "serving": {"host": "127.0.0.1", "port": 8000, "confidence_threshold": 0.7, "smoothing_window": 5},
    }
    prm = {
        "data": {"num_features": 63, "num_classes": len(DEFAULT_CLASSES), "train_ratio": 0.7, "val_ratio": 0.15, "test_ratio": 0.15, "random_seed": 42},
        "preprocessing": {"translation_norm": True, "scale_norm": True, "rotation_norm": False},
        "training": {"experiment_name": "test", "batch_size": 16, "epochs": 5, "learning_rate": 0.001, "hidden_dims": [32], "dropout": 0.0, "early_stopping_patience": 3, "random_seed": 42, "selection": {"primary_metric": "f1_macro", "tie_breaker": "accuracy", "latency_penalty": 0.0}},
    }
    cfg_path = tmp_path / "config.yaml"
    prm_path = tmp_path / "params.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w"), sort_keys=False)
    yaml.safe_dump(prm, open(prm_path, "w"), sort_keys=False)

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model = GestureMLP(input_dim=63, hidden_dims=(32,), num_classes=len(DEFAULT_CLASSES), dropout=0.0)
    ckpt_path = save_checkpoint(
        model,
        artifacts_dir / "best_model.pt",
        metadata={
            "run_name": "test-v1",
            "class_names": DEFAULT_CLASSES,
            "test_metrics": {"f1_macro": 0.91, "accuracy": 0.92, "inference_latency_ms": 0.5},
        },
    )
    for name, f1 in (("EXP-001", 0.80), ("EXP-002", 0.90)):
        save_checkpoint(
            GestureMLP(input_dim=63, hidden_dims=(16,), num_classes=len(DEFAULT_CLASSES), dropout=0.0),
            artifacts_dir / f"{name}.pt",
            metadata={
                "run_name": name,
                "class_names": DEFAULT_CLASSES,
                "test_metrics": {"f1_macro": f1, "accuracy": f1 + 0.01, "inference_latency_ms": 0.6},
            },
        )
    service = GestureInferenceService(
        model_path=ckpt_path,
        logger=InferenceLogger(tmp_path / "inference_log.csv"),
    )
    app = create_app(service=service, config_path=cfg_path, params_path=prm_path)
    return TestClient(app)


def test_studio_ui_and_health_endpoint(tmp_path):
    client = _build_test_client(tmp_path)
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "GestureOps Studio" in ui_resp.text

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid_landmarks_and_metrics(tmp_path):
    client = _build_test_client(tmp_path)
    landmarks = np.linspace(0.0, 1.0, 63, dtype=np.float32).tolist()

    resp = client.post("/predict", json={"landmarks": landmarks})
    assert resp.status_code == 200
    body = resp.json()
    assert body["gesture"] in DEFAULT_CLASSES
    assert 0.0 <= body["confidence"] <= 1.0
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4
    assert body["model_version"] == "test-v1"
    assert body["inference_time_ms"] >= 0.0

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json()["total_requests"] == 1
    assert (tmp_path / "inference_log.csv").exists()


def test_predict_rejects_invalid_payload_length(tmp_path):
    client = _build_test_client(tmp_path)
    resp = client.post("/predict", json={"landmarks": [0.1, 0.2, 0.3]})
    assert resp.status_code == 422


def test_model_info_and_classes_endpoints(tmp_path):
    client = _build_test_client(tmp_path)
    resp = client.get("/model/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["input_dim"] == 63
    assert body["num_classes"] == len(DEFAULT_CLASSES)
    assert body["class_names"] == DEFAULT_CLASSES

    add_resp = client.post("/classes", json={"name": "WAVE_HELLO", "action": "Greet"})
    assert add_resp.status_code == 200
    assert add_resp.json()["id"] == len(DEFAULT_CLASSES)
    assert add_resp.json()["name"] == "WAVE_HELLO"


def test_camera_and_pipeline_status_endpoints(tmp_path):
    client = _build_test_client(tmp_path)
    cam_resp = client.get("/camera/status")
    assert cam_resp.status_code == 200
    assert cam_resp.json()["running"] is False

    pipe_resp = client.get("/pipeline/status")
    assert pipe_resp.status_code == 200
    assert pipe_resp.json()["state"] == "idle"

    ds_resp = client.get("/datasets/summary")
    assert ds_resp.status_code == 200
    assert ds_resp.json()["total_rows"] == 0
    assert len(ds_resp.json()["missing_classes"]) == len(DEFAULT_CLASSES)

    drift_gate = client.post("/pipeline/retrain-if-drifted")
    assert drift_gate.status_code == 200
    assert drift_gate.json()["triggered"] is False


def test_inference_service_hot_reload_updates_classes(tmp_path):
    m1 = GestureMLP(input_dim=63, hidden_dims=(16,), num_classes=2, dropout=0.0)
    p1 = save_checkpoint(m1, tmp_path / "m1.pt", metadata={"run_name": "v1", "class_names": ["A", "B"]})
    svc = GestureInferenceService(model_path=p1)
    assert svc.get_model_info()["num_classes"] == 2

    m2 = GestureMLP(input_dim=63, hidden_dims=(16,), num_classes=3, dropout=0.0)
    p2 = save_checkpoint(m2, tmp_path / "m2.pt", metadata={"run_name": "v2", "class_names": ["A", "B", "C"]})
    svc.load(p2)

    info = svc.get_model_info()
    assert info["num_classes"] == 3
    assert info["class_names"] == ["A", "B", "C"]
    pred = svc.predict(np.linspace(0.0, 1.0, 63, dtype=np.float32).tolist(), log_event=False)
    assert pred["gesture"] in {"A", "B", "C"}


def test_prometheus_metrics_endpoint(tmp_path):
    client = _build_test_client(tmp_path)
    landmarks = np.linspace(0.0, 1.0, 63, dtype=np.float32).tolist()
    assert client.post("/predict", json={"landmarks": landmarks}).status_code == 200

    resp = client.get("/metrics/prometheus")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers["content-type"]
    assert "gestureops_predict_requests_total" in resp.text
    assert "gestureops_predict_latency_ms_bucket" in resp.text
    assert "gestureops_model_loaded 1.0" in resp.text


def test_experiments_endpoint_and_manual_promotion(tmp_path):
    client = _build_test_client(tmp_path)

    resp = client.get("/experiments")
    assert resp.status_code == 200
    body = resp.json()
    names = [run["run_name"] for run in body["runs"]]
    assert names == ["EXP-002", "EXP-001"]
    assert body["selection"]["primary_metric"] == "f1_macro"

    promo = client.post("/pipeline/promote/EXP-001")
    assert promo.status_code == 200
    assert promo.json()["promoted"] is True
    assert client.get("/model/info").json()["model_version"] == "EXP-001"
    assert client.post("/pipeline/promote/does-not-exist").status_code == 404
    assert client.post("/pipeline/promote/..%2Fevil").status_code in (400, 404)


def test_monitoring_status_and_auto_retrain_toggle(tmp_path):
    client = _build_test_client(tmp_path)

    status = client.get("/monitoring/status")
    assert status.status_code == 200
    assert status.json()["drift_monitor"]["enabled"] is False

    enabled = client.post("/monitoring/auto-retrain", params={"enabled": "true"})
    assert enabled.status_code == 200
    assert enabled.json()["auto_retrain"] is True

    disabled = client.post("/monitoring/auto-retrain", params={"enabled": "false"})
    assert disabled.status_code == 200
    assert disabled.json()["auto_retrain"] is False

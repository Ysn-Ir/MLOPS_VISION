"""Integration tests for the GestureOps FastAPI endpoints."""

from fastapi.testclient import TestClient
import numpy as np

from api.main import create_app
from src.models.classifier import GestureMLP, save_checkpoint
from src.monitoring.monitor import InferenceLogger
from src.serving.inference import DEFAULT_CLASSES, GestureInferenceService


def _build_test_client(tmp_path) -> TestClient:
    model = GestureMLP(input_dim=63, hidden_dims=(32,), num_classes=len(DEFAULT_CLASSES), dropout=0.0)
    ckpt_path = save_checkpoint(
        model,
        tmp_path / "best_model.pt",
        metadata={"run_name": "test-v1", "class_names": DEFAULT_CLASSES},
    )
    service = GestureInferenceService(
        model_path=ckpt_path,
        logger=InferenceLogger(tmp_path / "inference_log.csv"),
    )
    app = create_app(service=service)
    return TestClient(app)


def test_health_endpoint(tmp_path):
    client = _build_test_client(tmp_path)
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


def test_model_info_endpoint(tmp_path):
    client = _build_test_client(tmp_path)
    resp = client.get("/model/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["input_dim"] == 63
    assert body["num_classes"] == len(DEFAULT_CLASSES)
    assert body["class_names"] == DEFAULT_CLASSES

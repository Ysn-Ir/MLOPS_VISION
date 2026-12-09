"""Prometheus metrics for the GestureOps serving and retraining lifecycle."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

LATENCY_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0)


class ServingMetrics:
    """Per-application Prometheus registry.

    A dedicated ``CollectorRegistry`` is used instead of the global default one so
    that creating multiple FastAPI apps (for example in the test suite) never
    raises duplicate-timeseries errors.
    """

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.predict_requests = Counter(
            "gestureops_predict_requests_total",
            "Total successful inference requests grouped by predicted gesture.",
            ["gesture"],
            registry=self.registry,
        )
        self.predict_errors = Counter(
            "gestureops_predict_errors_total",
            "Total failed inference requests grouped by error type.",
            ["error"],
            registry=self.registry,
        )
        self.predict_latency = Histogram(
            "gestureops_predict_latency_ms",
            "End-to-end model inference latency in milliseconds.",
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )

        self.model_loaded = Gauge(
            "gestureops_model_loaded",
            "1 when a classifier checkpoint is loaded, 0 otherwise.",
            registry=self.registry,
        )
        self.model_info = Gauge(
            "gestureops_model_info",
            "Information about the currently served model (always 1).",
            ["version", "num_classes"],
            registry=self.registry,
        )
        self.model_promotions = Counter(
            "gestureops_model_promotions_total",
            "Number of models promoted to the champion artifact.",
            registry=self.registry,
        )
        self.last_promotion_timestamp = Gauge(
            "gestureops_last_model_promotion_timestamp_seconds",
            "Unix timestamp of the last model promotion.",
            registry=self.registry,
        )

        self.drifted_features = Gauge(
            "gestureops_drifted_features",
            "Number of features whose mean shifted beyond the drift threshold.",
            registry=self.registry,
        )
        self.max_mean_shift = Gauge(
            "gestureops_max_mean_shift",
            "Largest absolute feature mean shift between reference and current data.",
            registry=self.registry,
        )
        self.avg_confidence = Gauge(
            "gestureops_avg_confidence",
            "Average confidence of recent logged inference events.",
            registry=self.registry,
        )
        self.inference_events = Gauge(
            "gestureops_inference_events",
            "Number of inference events used in the latest drift check.",
            registry=self.registry,
        )
        self.drift_checks = Counter(
            "gestureops_drift_checks_total",
            "Drift checks grouped by outcome status.",
            ["status"],
            registry=self.registry,
        )
        self.last_drift_check_timestamp = Gauge(
            "gestureops_last_drift_check_timestamp_seconds",
            "Unix timestamp of the last completed drift check.",
            registry=self.registry,
        )

        self.retrain_runs = Counter(
            "gestureops_retrain_runs_total",
            "Automated retraining runs grouped by final state.",
            ["result"],
            registry=self.registry,
        )
        self.retrain_in_progress = Gauge(
            "gestureops_retrain_in_progress",
            "1 while an automated retraining run is executing, 0 otherwise.",
            registry=self.registry,
        )
        self.last_retrain_timestamp = Gauge(
            "gestureops_last_retrain_timestamp_seconds",
            "Unix timestamp of the last completed retraining run.",
            registry=self.registry,
        )

    def record_prediction(self, gesture: str, latency_ms: float) -> None:
        self.predict_requests.labels(gesture=gesture).inc()
        self.predict_latency.observe(max(0.0, float(latency_ms)))

    def record_prediction_error(self, error: str) -> None:
        self.predict_errors.labels(error=error).inc()

    def set_model(self, loaded: bool, version: str | None = None, num_classes: int | None = None) -> None:
        self.model_loaded.set(1 if loaded else 0)
        self.model_info.clear()
        if loaded:
            self.model_info.labels(
                version=str(version or "unknown"),
                num_classes=str(num_classes if num_classes is not None else "unknown"),
            ).set(1)

    def record_promotion(self, timestamp: float) -> None:
        self.model_promotions.inc()
        self.last_promotion_timestamp.set(timestamp)

    def record_drift(self, summary: dict, status: str, timestamp: float) -> None:
        self.drift_checks.labels(status=status).inc()
        self.last_drift_check_timestamp.set(timestamp)
        self.drifted_features.set(int(summary.get("drifted_feature_count", 0)))
        self.max_mean_shift.set(float(summary.get("max_mean_shift", 0.0)))
        if "avg_confidence" in summary:
            self.avg_confidence.set(float(summary["avg_confidence"]))
        self.inference_events.set(int(summary.get("current_rows", 0)))

    def record_drift_unavailable(self, status: str, timestamp: float) -> None:
        self.drift_checks.labels(status=status).inc()
        self.last_drift_check_timestamp.set(timestamp)

    def record_retrain(self, state: str, timestamp: float) -> None:
        self.retrain_runs.labels(result=state).inc()
        self.retrain_in_progress.set(1 if state == "running" else 0)
        if state != "running":
            self.last_retrain_timestamp.set(timestamp)

    def render(self) -> bytes:
        return generate_latest(self.registry)


PROMETHEUS_CONTENT_TYPE = CONTENT_TYPE_LATEST

"""Scheduled drift monitoring and optional automatic retraining for GestureOps."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Optional

import pandas as pd
import yaml

from src.monitoring.monitor import compute_basic_drift_summary


class DriftMonitor:
    """Periodically compare inference logs against the training reference data.

    The monitor is deliberately independent from FastAPI so it can also be used
    from a CLI/cron job. When ``auto_retrain`` is enabled it calls the injected
    retraining trigger, guarded by a cooldown and by the current pipeline state.
    """

    def __init__(
        self,
        config_path: str | Path = "configs/config.yaml",
        log_path: str | Path = "artifacts/inference_log.csv",
        trigger_retrain: Optional[Callable[[], bool]] = None,
        get_pipeline_status: Optional[Callable[[], Dict[str, Any]]] = None,
        on_summary: Optional[Callable[[Dict[str, Any]], None]] = None,
        interval_seconds: int = 0,
        auto_retrain: bool = False,
        max_drifted_features: int = 5,
        min_avg_confidence: float = 0.70,
        retrain_cooldown_seconds: float = 3600.0,
        now: Callable[[], float] = time.time,
    ) -> None:
        self.config_path = Path(config_path)
        self.log_path = Path(log_path)
        self.trigger_retrain = trigger_retrain
        self.get_pipeline_status = get_pipeline_status
        self.on_summary = on_summary
        self.interval_seconds = max(0, int(interval_seconds))
        self.auto_retrain = bool(auto_retrain)
        self.max_drifted_features = int(max_drifted_features)
        self.min_avg_confidence = float(min_avg_confidence)
        self.retrain_cooldown_seconds = float(retrain_cooldown_seconds)
        self._now = now

        self._lock = threading.RLock()
        self._run_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._checks = 0
        self._retrains_triggered = 0
        self._last_checked_at: Optional[str] = None
        self._last_retrain_at: Optional[float] = None
        self._last_result: Optional[Dict[str, Any]] = None
        self._last_error: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self.interval_seconds > 0

    def _read_train_csv(self) -> Path:
        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return Path(cfg["paths"]["processed_data_dir"]) / "train.csv"

    def _pipeline_is_running(self) -> bool:
        if self.get_pipeline_status is None:
            return False
        try:
            return str(self.get_pipeline_status().get("state", "")).lower() == "running"
        except Exception:
            return False

    def _unavailable(self, status: str, detail: Dict[str, Any]) -> Dict[str, Any]:
        result = {
            "status": status,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "auto_retrain": self.auto_retrain,
            "triggered": False,
            **detail,
        }
        self._store_result(result)
        return result

    def run_once(self) -> Dict[str, Any]:
        """Run one drift check and optionally trigger a retraining run."""
        with self._run_lock:
            train_csv = self._read_train_csv()

            if not train_csv.exists() or not self.log_path.exists():
                return self._unavailable(
                    "waiting_for_data",
                    {"train_csv_exists": train_csv.exists(), "log_exists": self.log_path.exists()},
                )

            reference_df = pd.read_csv(train_csv)
            current_df = pd.read_csv(self.log_path)
            if len(current_df) == 0:
                return self._unavailable("no_inference_events_logged", {"train_rows": int(len(reference_df))})

            summary = compute_basic_drift_summary(reference_df, current_df)
            drifted_count = int(summary.get("drifted_feature_count", 0))
            avg_confidence = float(summary.get("avg_confidence", 1.0))
            unhealthy = (
                drifted_count >= self.max_drifted_features
                or avg_confidence < self.min_avg_confidence
            )

            triggered = False
            trigger_reason = "monitoring_only"
            if unhealthy and self.auto_retrain:
                now = self._now()
                cooldown_left = (
                    self.retrain_cooldown_seconds - (now - self._last_retrain_at)
                    if self._last_retrain_at is not None
                    else 0.0
                )
                if self._pipeline_is_running():
                    trigger_reason = "retrain_already_running"
                elif cooldown_left > 0:
                    trigger_reason = f"retrain_cooldown_active ({cooldown_left:.0f}s left)"
                elif self.trigger_retrain is None:
                    trigger_reason = "retrain_trigger_not_configured"
                else:
                    try:
                        triggered = bool(self.trigger_retrain())
                        if triggered:
                            self._last_retrain_at = now
                            with self._lock:
                                self._retrains_triggered += 1
                        trigger_reason = "drift_threshold_exceeded" if triggered else "retrain_not_started"
                    except Exception as exc:  # pragma: no cover - defensive
                        trigger_reason = f"retrain_trigger_failed: {exc}"
            elif unhealthy:
                trigger_reason = "auto_retrain_disabled"

            result: Dict[str, Any] = {
                **summary,
                "status": "drifted" if unhealthy else "healthy",
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "auto_retrain": self.auto_retrain,
                "thresholds": {
                    "max_drifted_features": self.max_drifted_features,
                    "min_avg_confidence": self.min_avg_confidence,
                },
                "triggered": triggered,
                "trigger_reason": trigger_reason,
            }
            self._store_result(result)
            return result

    def _store_result(self, result: Dict[str, Any]) -> None:
        with self._lock:
            self._checks += 1
            self._last_checked_at = result["checked_at"]
            self._last_result = dict(result)
            self._last_error = None
        if self.on_summary is not None:
            try:
                self.on_summary(dict(result))
            except Exception:
                pass

    def set_auto_retrain(self, enabled: bool) -> None:
        with self._lock:
            self.auto_retrain = bool(enabled)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
            self._stop_event.wait(self.interval_seconds)

    def start(self) -> bool:
        """Start the background thread when monitoring is enabled."""
        if not self.enabled:
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop,
                name="gestureops-drift-monitor",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            thread_alive = self._thread is not None and self._thread.is_alive()
            return {
                "enabled": self.enabled,
                "thread_alive": thread_alive,
                "interval_seconds": self.interval_seconds,
                "auto_retrain": self.auto_retrain,
                "checks": self._checks,
                "retrains_triggered": self._retrains_triggered,
                "last_checked_at": self._last_checked_at,
                "last_retrain_at": (
                    datetime.fromtimestamp(self._last_retrain_at, tz=timezone.utc).isoformat()
                    if self._last_retrain_at is not None
                    else None
                ),
                "last_result": dict(self._last_result) if self._last_result else None,
                "last_error": self._last_error,
                "thresholds": {
                    "max_drifted_features": self.max_drifted_features,
                    "min_avg_confidence": self.min_avg_confidence,
                    "retrain_cooldown_seconds": self.retrain_cooldown_seconds,
                },
            }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the GestureOps drift monitor in the foreground (optionally auto-retrain)."
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--log", default=os.getenv("GESTUREOPS_INFERENCE_LOG", "artifacts/inference_log.csv"))
    parser.add_argument("--interval", type=int, default=int(os.getenv("GESTUREOPS_DRIFT_INTERVAL_SECONDS", "60")))
    parser.add_argument("--auto-retrain", action="store_true")
    parser.add_argument("--cooldown", type=float, default=float(os.getenv("GESTUREOPS_RETRAIN_COOLDOWN_SECONDS", "3600")))
    parser.add_argument("--max-drifted-features", type=int, default=5)
    parser.add_argument("--min-avg-confidence", type=float, default=0.70)
    parser.add_argument("--once", action="store_true", help="Run a single check and exit.")
    args = parser.parse_args()

    manager = None
    if args.auto_retrain:
        from src.pipelines.retrain import PipelineManager

        manager = PipelineManager(
            config_path=args.config,
            params_path=args.params,
            tracking_uri=os.getenv("GESTUREOPS_TRACKING_URI", "sqlite:///mlflow.db"),
        )

    monitor = DriftMonitor(
        config_path=args.config,
        log_path=args.log,
        trigger_retrain=manager.trigger_retrain if manager is not None else None,
        get_pipeline_status=manager.get_status if manager is not None else None,
        interval_seconds=args.interval,
        auto_retrain=args.auto_retrain,
        max_drifted_features=args.max_drifted_features,
        min_avg_confidence=args.min_avg_confidence,
        retrain_cooldown_seconds=args.cooldown,
    )

    if args.once:
        print(json.dumps(monitor.run_once(), indent=2))
        return

    print(f"Drift monitor running every {args.interval}s (auto_retrain={args.auto_retrain}).")
    monitor.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping drift monitor...")
    finally:
        monitor.stop()


if __name__ == "__main__":
    main()

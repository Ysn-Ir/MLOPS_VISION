"""Smoke-test the running GestureOps container over HTTP."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request

DEFAULT_LANDMARKS = [0.0] * 63


def _request(url: str, payload: dict | None = None, timeout: float = 10.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _get_text(url: str, timeout: float = 10.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8")


def wait_for_health(base_url: str, attempts: int, delay: float) -> dict:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            health = _request(f"{base_url}/health")
            if health.get("status") == "ok":
                print(f"Health OK after {attempt} attempt(s): {health}")
                return health
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
        time.sleep(delay)
    raise RuntimeError(f"API did not become healthy after {attempts} attempts: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test GestureOps container endpoints.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8005")
    parser.add_argument("--attempts", type=int, default=30)
    parser.add_argument("--delay", type=float, default=2.0)
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    health = wait_for_health(base_url, args.attempts, args.delay)
    if not health.get("model_loaded"):
        raise RuntimeError("Container is healthy but no model checkpoint is loaded.")

    model_info = _request(f"{base_url}/model/info")
    print(f"Model info: version={model_info.get('model_version')} classes={model_info.get('num_classes')}")
    if model_info.get("num_classes", 0) < 1:
        raise RuntimeError(f"Unexpected model info: {model_info}")

    prediction = _request(f"{base_url}/predict", payload={"landmarks": DEFAULT_LANDMARKS})
    print(f"Prediction: {prediction}")
    for key in ("gesture", "confidence", "probabilities", "model_version", "inference_time_ms"):
        if key not in prediction:
            raise RuntimeError(f"Missing '{key}' in prediction response: {prediction}")
    if not 0.0 <= float(prediction["confidence"]) <= 1.0:
        raise RuntimeError(f"Invalid confidence: {prediction['confidence']}")

    metrics = _get_text(f"{base_url}/metrics/prometheus")
    if "gestureops_predict_requests_total" not in metrics:
        raise RuntimeError("Prometheus metrics endpoint did not expose prediction counters.")
    print("Container smoke test passed.")


if __name__ == "__main__":
    main()

"""Real-time GestureOps desktop client.

Captures webcam frames, extracts 21 hand landmarks with MediaPipe,
normalizes them, queries the FastAPI inference server, smooths predictions,
and dispatches application actions.

Usage:
    1. Start the API server: uvicorn api.main:app --host 127.0.0.1 --port 8000
    2. Start the client:     python -m app.main
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from pathlib import Path
import sys
import time
from typing import Deque, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import requests
import yaml

from src.vision.camera import Camera
from src.vision.hand_detector import HandDetector, draw_landmarks
from src.vision.landmarks import normalize_landmarks


class PredictionSmoother:
    """Temporal majority-vote smoother with confidence thresholding."""

    def __init__(self, window_size: int = 5, confidence_threshold: float = 0.70) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1.")
        self.window_size = window_size
        self.confidence_threshold = confidence_threshold
        self._buffer: Deque[str] = deque(maxlen=window_size)

    def update(self, gesture: str, confidence: float) -> Optional[str]:
        """Record a prediction and return stabilized gesture if consensus is reached."""
        if confidence < self.confidence_threshold:
            return None

        self._buffer.append(gesture)
        if not self._buffer:
            return None

        top_gesture, count = Counter(self._buffer).most_common(1)[0]
        required_votes = (self.window_size // 2) + 1
        if count >= required_votes:
            return top_gesture
        return None

    def reset(self) -> None:
        """Clear buffered predictions (e.g. on NO_HAND)."""
        self._buffer.clear()


class ActionDispatcher:
    """Maps stabilized gestures to application actions with cooldown debouncing."""

    def __init__(self, action_map: Dict[str, str], cooldown_seconds: float = 1.0) -> None:
        self.action_map = dict(action_map)
        self.cooldown_seconds = cooldown_seconds
        self._last_action: Optional[str] = None
        self._last_trigger_time: float = 0.0

    def dispatch(self, gesture: Optional[str], now: Optional[float] = None) -> Optional[str]:
        """Return an action string when a new or cooled-down gesture is triggered."""
        if gesture is None or gesture not in self.action_map:
            return None

        current_time = time.monotonic() if now is None else now
        action = self.action_map[gesture]

        if (
            action == self._last_action
            and (current_time - self._last_trigger_time) < self.cooldown_seconds
        ):
            return None

        self._last_action = action
        self._last_trigger_time = current_time
        return action


def run_app(
    config_path: str = "configs/config.yaml",
    api_url: Optional[str] = None,
    camera_index: Optional[int] = None,
) -> None:
    """Run the live webcam gesture recognition loop."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    cam_cfg = config["camera"]
    dev_idx = cam_cfg["device_index"] if camera_index is None else camera_index
    mp_cfg = config["mediapipe"]
    srv_cfg = config["serving"]

    base_url = api_url or f"http://{srv_cfg['host']}:{srv_cfg['port']}"
    predict_url = f"{base_url.rstrip('/')}/predict"

    smoother = PredictionSmoother(
        window_size=srv_cfg["smoothing_window"],
        confidence_threshold=srv_cfg["confidence_threshold"],
    )
    dispatcher = ActionDispatcher(action_map=config["actions"], cooldown_seconds=1.0)

    session = requests.Session()
    last_action_text = "None"
    prev_time = time.perf_counter()

    with (
        Camera(
            device_index=dev_idx,
            width=cam_cfg["width"],
            height=cam_cfg["height"],
            fps=cam_cfg["fps"],
            flip_horizontal=cam_cfg["flip_horizontal"],
        ) as cam,
        HandDetector(
            model_path=mp_cfg["model_path"],
            max_num_hands=mp_cfg["max_num_hands"],
            min_detection_confidence=mp_cfg["min_detection_confidence"],
            min_tracking_confidence=mp_cfg["min_tracking_confidence"],
        ) as detector,
    ):
        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                continue

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            detection = detector.detect(frame)
            display_gesture = "NO_HAND"
            display_conf = 0.0
            api_status = "OK"

            if detection.detected and detection.landmarks is not None:
                draw_landmarks(frame, detection.landmarks)
                normalized = normalize_landmarks(detection.landmarks)
                try:
                    resp = session.post(
                        predict_url,
                        json={"landmarks": normalized.tolist(), "normalize": False},
                        timeout=0.5,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_gesture = data["gesture"]
                        raw_conf = float(data["confidence"])
                        display_gesture = raw_gesture
                        display_conf = raw_conf

                        stable = smoother.update(raw_gesture, raw_conf)
                        triggered = dispatcher.dispatch(stable)
                        if triggered is not None:
                            last_action_text = f"{triggered} ({stable})"
                            print(f"[ACTION] {last_action_text}")
                    else:
                        api_status = f"HTTP {resp.status_code}"
                except requests.RequestException:
                    api_status = "OFFLINE"
            else:
                smoother.reset()

            cv2.putText(
                frame,
                f"Gesture: {display_gesture} ({display_conf:.0%})",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0) if display_gesture != "NO_HAND" else (0, 165, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Action: {last_action_text}",
                (10, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | API: {api_status} | q to quit",
                (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 200, 200),
                1,
            )

            cv2.imshow("GestureOps Real-Time Client", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    session.close()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the GestureOps real-time desktop client.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--api-url", default=None, help="Override FastAPI base URL")
    parser.add_argument("--camera", type=int, default=None, help="Override camera device index (e.g. 0 or 1)")
    args = parser.parse_args()
    run_app(config_path=args.config, api_url=args.api_url, camera_index=args.camera)


if __name__ == "__main__":
    main()

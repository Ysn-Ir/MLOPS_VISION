"""Background webcam capture, MediaPipe landmark extraction, live inference, and recording for FastAPI."""

from __future__ import annotations

import csv
from pathlib import Path
import threading
import time
from typing import Any, Dict, Generator, Optional

import yaml

from src.data.collect import build_header, next_session_id
from src.serving.inference import GestureInferenceService
from src.serving.smoothing import ActionDispatcher, PredictionSmoother
from src.vision.landmarks import normalize_landmarks


class CameraStreamService:
    """Manages live webcam capture, inference, recording, and MJPEG frame streaming."""

    def __init__(
        self,
        inference_service: GestureInferenceService,
        config_path: str | Path = "configs/config.yaml",
    ) -> None:
        self.inference_service = inference_service
        self.config_path = Path(config_path)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._latest_jpeg: Optional[bytes] = None
        self._camera_index: int = 0
        self._running: bool = False
        self._last_error: Optional[str] = None

        self._current_gesture: str = "NO_HAND"
        self._current_confidence: float = 0.0
        self._current_action: str = "None"
        self._fps: float = 0.0

        # Live recording state
        self._recording: bool = False
        self._recording_label: int = 0
        self._recording_session_id: Optional[str] = None
        self._recording_path: Optional[Path] = None
        self._recorded_count: int = 0

    def _load_config(self) -> Dict[str, Any]:
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def start(self, camera_index: Optional[int] = None) -> Dict[str, Any]:
        """Start the background camera + MediaPipe loop if not already running."""
        with self._lock:
            if self._running and self._thread is not None and self._thread.is_alive():
                return self.get_status()

            cfg = self._load_config()
            self._camera_index = (
                cfg["camera"]["device_index"] if camera_index is None else int(camera_index)
            )
            self._last_error = None
            self._stop_event.clear()
            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()

        return self.get_status()

    def stop(self) -> Dict[str, Any]:
        """Stop the background camera loop and release hardware resources."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        with self._lock:
            self._running = False
            self._recording = False
            self._thread = None
        return self.get_status()

    def start_recording(self, label: int, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Enable recording detected landmarks to data/raw/<session_id>.csv."""
        cfg = self._load_config()
        classes = {int(k): v for k, v in cfg["classes"].items()}
        if label not in classes:
            raise ValueError(f"Unknown class label {label}. Valid: {sorted(classes.keys())}")

        raw_dir = Path(cfg["paths"]["raw_data_dir"])
        raw_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            sid = session_id or self._recording_session_id or next_session_id(raw_dir)
            out_path = raw_dir / f"{sid}.csv"
            if not out_path.exists():
                with open(out_path, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(build_header())

            self._recording_session_id = sid
            self._recording_path = out_path
            self._recording_label = label
            self._recording = True
            return self.get_status()

    def stop_recording(self) -> Dict[str, Any]:
        """Pause recording while keeping the camera stream active."""
        with self._lock:
            self._recording = False
            return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "camera_index": self._camera_index,
                "gesture": self._current_gesture,
                "confidence": round(self._current_confidence, 4),
                "action": self._current_action,
                "fps": round(self._fps, 1),
                "recording": self._recording,
                "recording_label": self._recording_label,
                "recording_session_id": self._recording_session_id,
                "recorded_count": self._recorded_count,
                "last_error": self._last_error,
            }

    def _capture_loop(self) -> None:
        cfg = self._load_config()
        cam_cfg = cfg["camera"]
        mp_cfg = cfg["mediapipe"]
        srv_cfg = cfg["serving"]

        smoother = PredictionSmoother(
            window_size=srv_cfg["smoothing_window"],
            confidence_threshold=srv_cfg["confidence_threshold"],
        )
        dispatcher = ActionDispatcher(action_map=cfg["actions"], cooldown_seconds=1.0)
        prev_time = time.perf_counter()

        try:
            import cv2
            from src.vision.camera import Camera
            from src.vision.hand_detector import HandDetector, draw_landmarks

            with (
                Camera(
                    device_index=self._camera_index,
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
                while not self._stop_event.is_set():
                    ok, frame = cam.read()
                    if not ok or frame is None:
                        time.sleep(0.02)
                        continue

                    now = time.perf_counter()
                    fps = 1.0 / max(now - prev_time, 1e-6)
                    prev_time = now

                    det = detector.detect(frame)
                    display_gesture = "NO_HAND"
                    display_conf = 0.0

                    if det.detected and det.landmarks is not None:
                        draw_landmarks(frame, det.landmarks)

                        # Handle live sample recording if active
                        with self._lock:
                            rec_active = self._recording
                            rec_path = self._recording_path
                            rec_label = self._recording_label
                            rec_sid = self._recording_session_id

                        if rec_active and rec_path is not None and rec_sid is not None:
                            flat = det.landmarks.reshape(-1).tolist()
                            with open(rec_path, "a", newline="", encoding="utf-8") as f:
                                csv.writer(f).writerow([*flat, rec_label, rec_sid])
                            with self._lock:
                                self._recorded_count += 1

                        # Run in-process inference if model is loaded
                        if self.inference_service.is_loaded:
                            norm = normalize_landmarks(det.landmarks)
                            pred = self.inference_service.predict(norm, normalize=False)
                            display_gesture = pred["gesture"]
                            display_conf = float(pred["confidence"])
                            stable = smoother.update(display_gesture, display_conf)
                            triggered = dispatcher.dispatch(stable)
                            if triggered is not None:
                                with self._lock:
                                    self._current_action = f"{triggered} ({stable})"
                    else:
                        smoother.reset()

                    with self._lock:
                        self._current_gesture = display_gesture
                        self._current_confidence = display_conf
                        self._fps = fps
                        action_text = self._current_action
                        rec_badge = (
                            f"REC cls={self._recording_label} ({self._recorded_count})"
                            if self._recording
                            else "LIVE"
                        )

                    cv2.putText(
                        frame,
                        f"{display_gesture} ({display_conf:.0%})",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 255, 0) if display_gesture != "NO_HAND" else (0, 165, 255),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"Action: {action_text} | {rec_badge}",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"Cam {self._camera_index} | FPS: {fps:.1f}",
                        (10, frame.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (200, 200, 200),
                        1,
                    )

                    encoded_ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if encoded_ok:
                        with self._lock:
                            self._latest_jpeg = buf.tobytes()

                    time.sleep(0.01)
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
        finally:
            with self._lock:
                self._running = False

    def frame_generator(self) -> Generator[bytes, None, None]:
        """Yield MJPEG frames for FastAPI StreamingResponse."""
        if not self._running:
            self.start()
        while not self._stop_event.is_set():
            with self._lock:
                jpg = self._latest_jpeg
                running = self._running
            if jpg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
            elif not running:
                break
            time.sleep(0.03)

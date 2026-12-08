"""MediaPipe HandLandmarker wrapper for 21-point hand landmark extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
import numpy as np

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("artifacts/hand_landmarker.task")

# Standard 21-landmark hand skeleton connections for OpenCV visualization.
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
)


@dataclass
class HandDetectionResult:
    """Result of running hand landmark detection on a single frame."""

    detected: bool
    landmarks: Optional[np.ndarray] = None  # Shape (21, 3), float32
    handedness: Optional[str] = None


def ensure_model_downloaded(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Download the MediaPipe hand_landmarker.task model if not already present."""
    model_path = Path(model_path)
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DEFAULT_MODEL_URL, str(model_path))
    return model_path


class HandDetector:
    """Extracts 21 3D hand landmarks from BGR webcam frames using MediaPipe Tasks."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        resolved_path = ensure_model_downloaded(Path(model_path))
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved_path)),
            running_mode=RunningMode.IMAGE,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def detect(self, bgr_frame: np.ndarray) -> HandDetectionResult:
        """Detect a hand in a BGR image and return 21 (x, y, z) landmarks or NO_HAND."""
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return HandDetectionResult(detected=False, landmarks=None, handedness=None)

        hand_lms = result.hand_landmarks[0]
        coords = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_lms],
            dtype=np.float32,
        )

        handedness = None
        if result.handedness and result.handedness[0]:
            handedness = result.handedness[0][0].category_name

        return HandDetectionResult(
            detected=True,
            landmarks=coords,
            handedness=handedness,
        )

    def close(self) -> None:
        """Release MediaPipe HandLandmarker resources."""
        self._landmarker.close()

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def draw_landmarks(frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Draw 21 hand landmarks and skeleton connections onto a BGR frame."""
    h, w = frame.shape[:2]
    points = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 0), 2)

    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

    return frame

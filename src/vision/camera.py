"""Webcam capture wrapper using OpenCV."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import cv2
import numpy as np


class Camera:
    """Manages OpenCV VideoCapture lifecycle and frame acquisition."""

    def __init__(
        self,
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        flip_horizontal: bool = True,
    ) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self.fps = fps
        self.flip_horizontal = flip_horizontal
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        """Open the webcam device and apply capture properties."""
        if self._cap is not None and self._cap.isOpened():
            return

        cap = (
            cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
            if os.name == "nt"
            else cv2.VideoCapture(self.device_index)
        )
        if not cap.isOpened() and os.name == "nt":
            cap.release()
            cap = cv2.VideoCapture(self.device_index)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open camera at index {self.device_index}.")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap = cap

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single BGR frame from the webcam."""
        if self._cap is None or not self._cap.isOpened():
            raise RuntimeError("Camera is not opened. Call open() first.")

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None

        if self.flip_horizontal:
            frame = cv2.flip(frame, 1)

        return True, frame

    def release(self) -> None:
        """Release the underlying VideoCapture resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

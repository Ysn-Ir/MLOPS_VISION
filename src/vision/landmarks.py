"""Shared hand landmark validation and normalization utilities.

This module is the single source of truth for converting raw 21x3 MediaPipe
hand landmarks into normalized 63-dimensional feature vectors for both
training and real-time inference.
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
NUM_FEATURES = NUM_LANDMARKS * COORDS_PER_LANDMARK
WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9

LandmarkInput = Union[np.ndarray, Sequence[float], Sequence[Sequence[float]]]


def validate_landmarks(landmarks: LandmarkInput) -> np.ndarray:
    """Validate and reshape raw landmarks into a (21, 3) float32 array.

    Args:
        landmarks: Flat 63-element sequence/array or (21, 3) array of (x, y, z).

    Returns:
        A contiguous float32 numpy array of shape (21, 3).

    Raises:
        ValueError: If the shape is not (63,) or (21, 3), or contains NaN/inf.
    """
    arr = np.asarray(landmarks, dtype=np.float32)

    if arr.shape == (NUM_FEATURES,):
        arr = arr.reshape(NUM_LANDMARKS, COORDS_PER_LANDMARK)
    elif arr.shape != (NUM_LANDMARKS, COORDS_PER_LANDMARK):
        raise ValueError(
            f"Expected landmarks shape ({NUM_FEATURES},) or "
            f"({NUM_LANDMARKS}, {COORDS_PER_LANDMARK}), got {arr.shape}."
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError("Landmarks contain NaN or infinite values.")

    return arr.copy()


def normalize_landmarks(
    landmarks: LandmarkInput,
    translation_norm: bool = True,
    scale_norm: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    """Normalize 21 hand landmarks into a 63-D feature vector.

    Step 1 (Translation): Shift origin to the wrist landmark (index 0).
    Step 2 (Scale): Divide by the Euclidean distance from wrist (0) to
        middle-finger MCP (9), with a fallback guard against zero division.

    Args:
        landmarks: Raw landmarks of shape (63,) or (21, 3).
        translation_norm: Whether to center landmarks at the wrist.
        scale_norm: Whether to divide by wrist-to-middle-MCP distance.
        eps: Minimum scale threshold to avoid division by zero.

    Returns:
        Normalized float32 array of shape (63,).
    """
    pts = validate_landmarks(landmarks)

    if scale_norm:
        ref_dist = float(np.linalg.norm(pts[MIDDLE_MCP_INDEX] - pts[WRIST_INDEX]))
        if ref_dist < eps:
            # Fallback to max distance from wrist if middle MCP coincides with wrist.
            dists = np.linalg.norm(pts - pts[WRIST_INDEX], axis=1)
            ref_dist = float(np.max(dists))
        scale = ref_dist if ref_dist >= eps else 1.0
    else:
        scale = 1.0

    if translation_norm:
        pts = pts - pts[WRIST_INDEX]

    if scale_norm:
        pts = pts / scale

    return pts.reshape(NUM_FEATURES).astype(np.float32)

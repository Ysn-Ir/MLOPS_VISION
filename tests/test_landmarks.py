"""Unit tests for landmark validation."""

import numpy as np
import pytest

from src.vision.hand_detector import HandDetector, draw_landmarks
from src.vision.landmarks import NUM_FEATURES, validate_landmarks


def test_hand_detector_returns_no_hand_on_blank_frame():
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    with HandDetector() as detector:
        result = detector.detect(blank)

    assert result.detected is False
    assert result.landmarks is None
    assert result.handedness is None


def test_draw_landmarks_preserves_frame_shape():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    landmarks = np.full((21, 3), 0.5, dtype=np.float32)
    annotated = draw_landmarks(frame.copy(), landmarks)
    assert annotated.shape == frame.shape


def test_validate_landmarks_accepts_flat_and_matrix_shapes():
    flat = np.arange(NUM_FEATURES, dtype=np.float32)
    matrix = flat.reshape(21, 3)

    out_flat = validate_landmarks(flat)
    out_matrix = validate_landmarks(matrix)

    assert out_flat.shape == (21, 3)
    assert out_matrix.shape == (21, 3)
    assert out_flat.dtype == np.float32
    np.testing.assert_allclose(out_flat, out_matrix)


@pytest.mark.parametrize("bad_shape", [(62,), (64,), (20, 3), (21, 2)])
def test_validate_landmarks_rejects_invalid_shape(bad_shape):
    with pytest.raises(ValueError, match="Expected landmarks shape"):
        validate_landmarks(np.zeros(bad_shape, dtype=np.float32))


def test_validate_landmarks_rejects_non_finite_values():
    arr = np.zeros(NUM_FEATURES, dtype=np.float32)
    arr[10] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_landmarks(arr)

    arr[10] = np.inf
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_landmarks(arr)

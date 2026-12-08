"""Unit tests for shared landmark normalization invariants."""

import numpy as np

from src.vision.landmarks import MIDDLE_MCP_INDEX, NUM_FEATURES, WRIST_INDEX, normalize_landmarks


def _make_sample_hand() -> np.ndarray:
    rng = np.random.default_rng(42)
    pts = rng.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)
    pts[WRIST_INDEX] = np.array([0.4, 0.7, 0.0], dtype=np.float32)
    pts[MIDDLE_MCP_INDEX] = np.array([0.4, 0.5, 0.0], dtype=np.float32)
    return pts


def test_translation_invariance():
    hand = _make_sample_hand()
    shifted = hand + np.array([0.25, -0.30, 0.15], dtype=np.float32)

    norm_a = normalize_landmarks(hand)
    norm_b = normalize_landmarks(shifted)

    assert norm_a.shape == (NUM_FEATURES,)
    np.testing.assert_allclose(norm_a[:3], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(norm_a, norm_b, atol=1e-5)


def test_scale_invariance():
    hand = _make_sample_hand()
    scaled = hand * 3.5

    norm_a = normalize_landmarks(hand)
    norm_b = normalize_landmarks(scaled)

    np.testing.assert_allclose(norm_a, norm_b, atol=1e-5)


def test_middle_mcp_unit_distance_after_normalization():
    hand = _make_sample_hand()
    norm = normalize_landmarks(hand).reshape(21, 3)

    dist = np.linalg.norm(norm[MIDDLE_MCP_INDEX] - norm[WRIST_INDEX])
    np.testing.assert_allclose(dist, 1.0, atol=1e-6)


def test_zero_division_guard_on_collapsed_landmarks():
    collapsed = np.zeros((21, 3), dtype=np.float32)
    norm = normalize_landmarks(collapsed)

    assert norm.shape == (NUM_FEATURES,)
    assert np.all(np.isfinite(norm))
    np.testing.assert_allclose(norm, 0.0)

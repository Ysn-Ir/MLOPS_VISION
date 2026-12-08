"""Prediction smoothing and debounced action dispatching."""

from __future__ import annotations

from collections import Counter, deque
import time
from typing import Deque, Dict, Optional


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

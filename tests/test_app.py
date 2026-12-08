"""Unit tests for prediction smoothing and action dispatching."""

from app.main import ActionDispatcher, PredictionSmoother


def test_prediction_smoother_requires_confidence_and_majority():
    smoother = PredictionSmoother(window_size=5, confidence_threshold=0.7)

    # Low confidence frames are ignored
    assert smoother.update("FIST", 0.4) is None
    assert smoother.update("FIST", 0.5) is None

    # First 2 high-confidence frames are below majority (3 of 5)
    assert smoother.update("THUMBS_UP", 0.9) is None
    assert smoother.update("THUMBS_UP", 0.85) is None

    # 3rd frame reaches majority
    assert smoother.update("THUMBS_UP", 0.92) == "THUMBS_UP"

    smoother.reset()
    assert smoother.update("FIST", 0.9) is None


def test_action_dispatcher_debounces_repeated_gesture():
    dispatcher = ActionDispatcher(
        action_map={"THUMBS_UP": "Confirm", "FIST": "Stop"},
        cooldown_seconds=1.0,
    )

    assert dispatcher.dispatch("THUMBS_UP", now=10.0) == "Confirm"
    # Within cooldown -> suppressed
    assert dispatcher.dispatch("THUMBS_UP", now=10.5) is None
    # Different gesture -> fires immediately
    assert dispatcher.dispatch("FIST", now=10.6) == "Stop"
    # Same gesture after cooldown -> fires again
    assert dispatcher.dispatch("FIST", now=12.0) == "Stop"

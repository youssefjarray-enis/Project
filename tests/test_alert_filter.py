"""Unit tests for the Four-Level False Alert Filter."""
import pytest
from core.false_alert_filter import FalseAlertFilter

def test_smoothing_and_min_frames():
    """Verify that a single high-score frame does NOT trigger an alert immediately."""
    flt = FalseAlertFilter(
        window_size=20,
        activation_threshold=0.68,
        deactivation_threshold=0.35,
        cooldown_seconds=3.0,
        min_interaction_frames=5
    )

    # Single spike
    verdicts = flt.process(track_id=1, raw_scores={"pocket_score": 0.95}, current_time=100.0)
    p_res = verdicts["pocket_concealment"]

    # Must NOT trigger because only 1 observation < min_interaction_frames (5)
    assert p_res["trigger_alert"] is False
    assert p_res["is_active_hysteresis"] is False

def test_hysteresis_activation_and_deactivation():
    """Verify activation requires >= 0.68 and persists until dropping below 0.35."""
    flt = FalseAlertFilter(
        window_size=10,
        activation_threshold=0.68,
        deactivation_threshold=0.35,
        cooldown_seconds=0.0,  # disable cooldown for hysteresis test
        min_interaction_frames=3
    )

    # Feed sustained high scores to trigger activation
    for t in range(5):
        verdicts = flt.process(track_id=1, raw_scores={"clothing_score": 0.85}, current_time=float(t))

    res = verdicts["under_clothing_concealment"]
    assert res["is_active_hysteresis"] is True
    assert res["trigger_alert"] is True

    # Drop score to 0.45 (between deactivation 0.35 and activation 0.68)
    # Due to hysteresis, it should REMAIN active!
    verdicts = flt.process(track_id=1, raw_scores={"clothing_score": 0.45}, current_time=6.0)
    res = verdicts["under_clothing_concealment"]
    assert res["is_active_hysteresis"] is True

    # Feed sustained zero scores to deactivate
    for t in range(7, 20):
        verdicts = flt.process(track_id=1, raw_scores={"clothing_score": 0.0}, current_time=float(t))

    res = verdicts["under_clothing_concealment"]
    assert res["is_active_hysteresis"] is False

def test_cooldown_anti_spam():
    """Verify that alerts are throttled by the cooldown interval."""
    flt = FalseAlertFilter(
        window_size=5,
        activation_threshold=0.60,
        deactivation_threshold=0.30,
        cooldown_seconds=3.0,
        min_interaction_frames=2
    )

    # 1. Warm up to trigger first alert
    flt.process(track_id=1, raw_scores={"backpack_score": 0.85}, current_time=10.0)
    v1 = flt.process(track_id=1, raw_scores={"backpack_score": 0.85}, current_time=10.5)
    assert v1["backpack_concealment"]["trigger_alert"] is True

    # 2. Next second (within 3.0s cooldown): should be SUPPRESSED
    v2 = flt.process(track_id=1, raw_scores={"backpack_score": 0.85}, current_time=11.5)
    assert v2["backpack_concealment"]["passed_cooldown"] is False
    assert v2["backpack_concealment"]["trigger_alert"] is False

    # 3. After cooldown elapsed (t=14.0 >= 10.5 + 3.0): should trigger again
    v3 = flt.process(track_id=1, raw_scores={"backpack_score": 0.85}, current_time=14.0)
    assert v3["backpack_concealment"]["passed_cooldown"] is True
    assert v3["backpack_concealment"]["trigger_alert"] is True

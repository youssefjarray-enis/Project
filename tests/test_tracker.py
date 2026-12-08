"""Unit tests for Multi-Person DeepSORT Tracker."""
import pytest
import numpy as np
from core.deepsort_tracker import MultiPersonTracker

def test_tracker_initialization():
    tracker = MultiPersonTracker(max_age=15, n_init=2)
    assert tracker.tracker is not None
    assert len(tracker.tracks) == 0

def test_tracker_update_lifecycle():
    tracker = MultiPersonTracker(max_age=15, n_init=1)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 1. Provide detection
    formatted_dets = [([100, 100, 80, 180], 0.90, "person")]
    tracks = tracker.update(formatted_dets, frame)

    assert isinstance(tracks, list)
    if len(tracks) > 0:
        t = tracks[0]
        assert "track_id" in t
        assert "box_xyxy" in t
        assert t["is_confirmed"] is True

        # Check trajectory history recorded
        tid = t["track_id"]
        ptrack = tracker.get_track_history(tid)
        assert ptrack is not None
        assert len(ptrack.trajectory) >= 1

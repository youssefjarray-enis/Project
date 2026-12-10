"""Unit tests for per-person ROI PoseEstimator."""
from types import SimpleNamespace
import numpy as np
from core.pose_estimator import PoseEstimator


def _fake_mediapipe_result(roi_x=0.5, roi_y=0.5):
    landmarks = [SimpleNamespace(x=roi_x, y=roi_y, visibility=0.95) for _ in range(33)]
    return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=landmarks))


def test_roi_crop_maps_landmarks_to_person_region():
    estimator = PoseEstimator(use_roi_crop=True, roi_padding=0.0)
    # Replace MediaPipe Pose with a deterministic stub returning center (0.5, 0.5) of the crop
    crops_seen = []

    class StubPose:
        def process(self, rgb):
            crops_seen.append(rgb.shape)
            return _fake_mediapipe_result(0.5, 0.5)

        def close(self):
            pass

    estimator.pose.close()
    estimator.pose = StubPose()

    frame = np.zeros((400, 800, 3), dtype=np.uint8)
    # Person 1 on the left [100, 100, 200, 300], Person 2 on the right [500, 100, 700, 300]
    p1 = estimator.process_person(frame, track_id=1, box_xyxy=[100, 100, 200, 300])
    p2 = estimator.process_person(frame, track_id=2, box_xyxy=[500, 100, 700, 300])

    assert crops_seen[0] == (200, 100, 3)
    assert crops_seen[1] == (200, 200, 3)
    assert p1["landmarks"]["nose"]["px"] == 150
    assert p1["landmarks"]["nose"]["py"] == 200
    assert p2["landmarks"]["nose"]["px"] == 600
    assert p2["landmarks"]["nose"]["py"] == 200

    # Cleanup removes stale tracks
    estimator.cleanup_old_tracks([2])
    assert estimator.get_history(1) is None
    assert estimator.get_history(2) is not None


def test_per_track_adaptive_frame_skipping():
    estimator = PoseEstimator(
        use_roi_crop=True,
        adaptive_frame_skipping=True,
        frame_interval_cpu=2,
        is_gpu=False,
    )
    calls = []

    class StubPose:
        def process(self, rgb):
            calls.append(1)
            return _fake_mediapipe_result(0.5, 0.5)

        def close(self):
            pass

    estimator.pose.close()
    estimator.pose = StubPose()

    frame = np.zeros((400, 800, 3), dtype=np.uint8)
    # Frame 1: both track 1 and track 2 are on step 0 -> both processed
    estimator.process_person(frame, track_id=1, box_xyxy=[100, 100, 200, 300])
    estimator.process_person(frame, track_id=2, box_xyxy=[500, 100, 700, 300])
    assert len(calls) == 2

    # Frame 2: both track 1 and track 2 are on step 1 -> both skipped via cached history
    estimator.process_person(frame, track_id=1, box_xyxy=[100, 100, 200, 300])
    estimator.process_person(frame, track_id=2, box_xyxy=[500, 100, 700, 300])
    assert len(calls) == 2

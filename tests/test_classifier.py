"""Unit tests for Behavioral Kinematic Classifier."""
import pytest
from core.action_classifier import KinematicRuleBehaviorClassifier

def make_mock_pose(lw_pos=(0.5, 0.5), rw_pos=(0.5, 0.5)):
    """Creates a mock pose landmark structure."""
    return {
        "has_pose": True,
        "landmarks": {
            "left_shoulder": {"roi_x": 0.40, "roi_y": 0.20, "x": 0.40, "y": 0.20},
            "right_shoulder": {"roi_x": 0.60, "roi_y": 0.20, "x": 0.60, "y": 0.20},
            "left_hip": {"roi_x": 0.42, "roi_y": 0.65, "x": 0.42, "y": 0.65},
            "right_hip": {"roi_x": 0.58, "roi_y": 0.65, "x": 0.58, "y": 0.65},
            "left_wrist": {"roi_x": lw_pos[0], "roi_y": lw_pos[1], "x": lw_pos[0], "y": lw_pos[1]},
            "right_wrist": {"roi_x": rw_pos[0], "roi_y": rw_pos[1], "x": rw_pos[0], "y": rw_pos[1]}
        }
    }

def test_empty_or_insufficient_pose():
    classifier = KinematicRuleBehaviorClassifier()
    scores = classifier.evaluate(track_id=1, pose_history=[])
    assert scores["pocket_score"] == 0.0
    assert scores["clothing_score"] == 0.0
    assert scores["backpack_score"] == 0.0
    assert scores["handbag_score"] == 0.0

def test_pocket_concealment_detection():
    classifier = KinematicRuleBehaviorClassifier(min_dwell_frames=4)
    # Right wrist at hip level (0.58, 0.66) -> very close to right hip (0.58, 0.65)
    pocket_poses = [make_mock_pose(rw_pos=(0.58, 0.66)) for _ in range(8)]
    scores = classifier.evaluate(track_id=1, pose_history=pocket_poses)
    assert scores["pocket_score"] >= 0.70

def test_clothing_concealment_detection():
    classifier = KinematicRuleBehaviorClassifier(min_dwell_frames=4)
    # Wrists at mid-chest/torso (0.50, 0.40)
    clothing_poses = [make_mock_pose(lw_pos=(0.50, 0.40), rw_pos=(0.50, 0.40)) for _ in range(8)]
    scores = classifier.evaluate(track_id=1, pose_history=clothing_poses)
    assert scores["clothing_score"] >= 0.70

def test_backpack_concealment_detection():
    classifier = KinematicRuleBehaviorClassifier(min_dwell_frames=4)
    # Right wrist near right shoulder (0.60, 0.22)
    backpack_poses = [make_mock_pose(rw_pos=(0.60, 0.22)) for _ in range(8)]
    scores = classifier.evaluate(track_id=1, pose_history=backpack_poses)
    assert scores["backpack_score"] >= 0.70

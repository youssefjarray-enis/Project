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
    assert "handbag_score" not in scores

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


def test_scale_invariant_distant_person_no_false_positive():
    """A small/distant person whose arm is extended away from hip must not trigger pocket alert."""
    classifier = KinematicRuleBehaviorClassifier(pocket_hip_proximity=0.20, min_dwell_frames=4)
    # Small person: torso height = 0.10 (shoulders y=0.40, hips y=0.50).
    # Wrist is 0.12 normalized image units away from hip (> 1.2x full torso height!).
    distant_pose = {
        "has_pose": True,
        "landmarks": {
            "left_shoulder": {"x": 0.48, "y": 0.40},
            "right_shoulder": {"x": 0.52, "y": 0.40},
            "left_hip": {"x": 0.48, "y": 0.50},
            "right_hip": {"x": 0.52, "y": 0.50},
            "left_wrist": {"x": 0.36, "y": 0.50},
            "right_wrist": {"x": 0.64, "y": 0.50},
        },
    }
    scores = classifier.evaluate(track_id=2, pose_history=[distant_pose] * 8)
    assert scores["pocket_score"] == 0.0


def test_from_thresholds_config_wiring():
    cfg = {
        "behaviors": {
            "pocket_concealment": {"enabled": False, "proximity_hip_threshold": 0.15, "min_dwell_frames": 5},
            "under_clothing_concealment": {"enabled": True, "proximity_torso_threshold": 0.30, "min_dwell_frames": 3},
            "backpack_concealment": {"enabled": True, "proximity_shoulder_threshold": 0.25, "min_dwell_frames": 4},
        }
    }
    classifier = KinematicRuleBehaviorClassifier.from_thresholds_config(cfg)
    assert classifier.pocket_hip_proximity == 0.15
    assert classifier.clothing_torso_proximity == 0.30
    poses = [make_mock_pose(rw_pos=(0.58, 0.66)) for _ in range(8)]
    scores = classifier.evaluate(track_id=1, pose_history=poses)
    assert scores["pocket_score"] == 0.0


def test_person_only_without_object_touch_is_capped():
    """When touch_context reports no object interaction, person-only pose is capped below alert threshold."""
    classifier = KinematicRuleBehaviorClassifier(min_dwell_frames=4, pose_only_max_score=0.55)
    pocket_poses = [make_mock_pose(rw_pos=(0.58, 0.66)) for _ in range(8)]
    no_object_ctx = {
        "has_active_touch": False,
        "has_recent_touch": False,
        "concealment_boosts": {"pocket_score": 0.0, "clothing_score": 0.0, "backpack_score": 0.0},
    }
    scores = classifier.evaluate(track_id=1, pose_history=pocket_poses, touch_context=no_object_ctx)
    assert scores["pocket_score"] <= 0.55


def test_from_thresholds_config_fps_scaling():
    cfg = {
        "behaviors": {
            "pocket_concealment": {"enabled": True, "proximity_hip_threshold": 0.22, "min_dwell_frames": 4},
            "under_clothing_concealment": {"enabled": True, "proximity_torso_threshold": 0.22, "min_dwell_frames": 4},
            "backpack_concealment": {"enabled": True, "proximity_shoulder_threshold": 0.25, "min_dwell_frames": 4},
        }
    }
    clf_60 = KinematicRuleBehaviorClassifier.from_thresholds_config(cfg, fps_scale=2.0)
    assert clf_60.min_dwell_by_behavior["pocket_score"] == 8
    assert clf_60.min_dwell_frames == 8

    clf_15 = KinematicRuleBehaviorClassifier.from_thresholds_config(cfg, fps_scale=0.5)
    assert clf_15.min_dwell_by_behavior["pocket_score"] == 2
    assert clf_15.min_dwell_frames == 2

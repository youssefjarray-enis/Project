"""Unit tests for ObjectConcealmentTracker and object-guided suspicion criteria."""
from core.object_touch_detector import ObjectTouchDetector
from core.concealment_tracker import ObjectConcealmentTracker
from core.action_classifier import KinematicRuleBehaviorClassifier


def _make_person_pose(wrist_xy=(260, 290), shoulder_y=160, hip_y=360):
    fw, fh = 1280.0, 720.0
    wx, wy = wrist_xy
    return {
        "has_pose": True,
        "landmarks": {
            "left_shoulder": {"px": 180, "py": shoulder_y, "x": 180 / fw, "y": shoulder_y / fh, "visibility": 0.9},
            "right_shoulder": {"px": 250, "py": shoulder_y, "x": 250 / fw, "y": shoulder_y / fh, "visibility": 0.9},
            "left_hip": {"px": 185, "py": hip_y, "x": 185 / fw, "y": hip_y / fh, "visibility": 0.9},
            "right_hip": {"px": 245, "py": hip_y, "x": 245 / fw, "y": hip_y / fh, "visibility": 0.9},
            "left_wrist": {"px": 175, "py": 300, "x": 175 / fw, "y": 300 / fh, "visibility": 0.9},
            "right_wrist": {"px": wx, "py": wy, "x": wx / fw, "y": wy / fh, "visibility": 0.9},
        },
    }


def test_touched_object_hidden_triggers_suspicion():
    """Touching an object and then hiding it inside torso/jacket triggers high suspicion."""
    touch_detector = ObjectTouchDetector(hand_touch_margin_px=35.0, hand_touch_margin_ratio=0.0)
    conceal_tracker = ObjectConcealmentTracker(
        min_touch_frames=2,
        disappear_confirm_frames=3,
        concealment_boost_score=0.90,
    )
    classifier = KinematicRuleBehaviorClassifier(pose_only_max_score=0.55)

    tracks = [{"track_id": 1, "box_xyxy": [150.0, 120.0, 310.0, 520.0]}]
    poses = {1: _make_person_pose(wrist_xy=(225, 255))}

    # Frames 1-2: Person touches bottle at torso height
    dets_with_bottle = [
        {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
        {"box_xyxy": [210.0, 220.0, 250.0, 290.0], "confidence": 0.85, "class_id": 39, "class_name": "bottle"},
    ]
    for f in range(2):
        t_res = touch_detector.detect_touches(dets_with_bottle, tracks, poses, frame_shape=(720, 1280))
        c_res = conceal_tracker.update(tracks, t_res, poses, frame_shape=(720, 1280), current_time=float(f))
        assert c_res["concealed_objects"] == []
        assert c_res["person_contexts"][1]["has_active_touch"] is True

    # Frames 3-5: Bottle disappears (hidden under clothing) while person stays in scene
    dets_hidden = [
        {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
    ]
    for f in range(2, 5):
        t_res = touch_detector.detect_touches(dets_hidden, tracks, poses, frame_shape=(720, 1280))
        c_res = conceal_tracker.update(tracks, t_res, poses, frame_shape=(720, 1280), current_time=float(f))

    assert len(c_res["concealed_objects"]) == 1
    evt = c_res["concealed_objects"][0]
    assert evt["object_class"] == "bottle"
    assert evt["behavior_category"] == "under_clothing_concealment"

    ctx = c_res["person_contexts"][1]
    scores = classifier.evaluate(1, [poses[1]] * 6, touch_context=ctx)
    assert scores["clothing_score"] >= 0.85


def test_touched_object_put_in_backpack_triggers_backpack_concealment():
    """Item touching a backpack and disappearing flags backpack_concealment."""
    touch_detector = ObjectTouchDetector(hand_touch_margin_px=35.0, object_touch_margin_px=20.0)
    conceal_tracker = ObjectConcealmentTracker(min_touch_frames=2, disappear_confirm_frames=2)

    tracks = [{"track_id": 1, "box_xyxy": [150.0, 120.0, 310.0, 520.0]}]
    poses = {1: _make_person_pose(wrist_xy=(260, 190))}
    backpack_det = {"box_xyxy": [250.0, 150.0, 330.0, 270.0], "confidence": 0.88, "class_id": 24, "class_name": "backpack"}
    bottle_det = {"box_xyxy": [240.0, 180.0, 275.0, 240.0], "confidence": 0.84, "class_id": 39, "class_name": "bottle"}

    dets_with_both = [
        {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
        backpack_det,
        bottle_det,
    ]
    for f in range(2):
        t_res = touch_detector.detect_touches(dets_with_both, tracks, poses, frame_shape=(720, 1280))
        conceal_tracker.update(tracks, t_res, poses, detected_bags=[backpack_det], frame_shape=(720, 1280), current_time=float(f))

    # Bottle vanishes inside backpack
    dets_after = [
        {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
        backpack_det,
    ]
    for f in range(2, 4):
        t_res = touch_detector.detect_touches(dets_after, tracks, poses, frame_shape=(720, 1280))
        c_res = conceal_tracker.update(tracks, t_res, poses, detected_bags=[backpack_det], frame_shape=(720, 1280), current_time=float(f))

    assert len(c_res["concealed_objects"]) == 1
    assert c_res["concealed_objects"][0]["behavior_category"] == "backpack_concealment"


def test_reappearing_object_or_left_behind_no_concealment():
    """Brief 1-frame flicker or leaving the item visible on shelf does not trigger concealment."""
    touch_detector = ObjectTouchDetector(hand_touch_margin_px=35.0)
    conceal_tracker = ObjectConcealmentTracker(min_touch_frames=2, disappear_confirm_frames=3)

    tracks = [{"track_id": 1, "box_xyxy": [150.0, 120.0, 310.0, 520.0]}]
    poses = {1: _make_person_pose(wrist_xy=(225, 255))}
    dets_visible = [
        {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
        {"box_xyxy": [210.0, 220.0, 250.0, 290.0], "confidence": 0.85, "class_id": 39, "class_name": "bottle"},
    ]
    dets_missing = [
        {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
    ]

    # Touch for 2 frames
    for f in range(2):
        t_res = touch_detector.detect_touches(dets_visible, tracks, poses, frame_shape=(720, 1280))
        conceal_tracker.update(tracks, t_res, poses, frame_shape=(720, 1280), current_time=float(f))

    # Flicker missing for 2 frames (< disappear_confirm_frames=3), then reappears
    for f in range(2, 4):
        t_res = touch_detector.detect_touches(dets_missing, tracks, poses, frame_shape=(720, 1280))
        c_res = conceal_tracker.update(tracks, t_res, poses, frame_shape=(720, 1280), current_time=float(f))
        assert c_res["concealed_objects"] == []

    t_res = touch_detector.detect_touches(dets_visible, tracks, poses, frame_shape=(720, 1280))
    c_res = conceal_tracker.update(tracks, t_res, poses, frame_shape=(720, 1280), current_time=4.0)
    assert c_res["concealed_objects"] == []


def test_moved_object_stable_near_body_triggers_suspicion():
    """Object moved from initial shelf position and kept stable near body -> Suspicious."""
    touch_detector = ObjectTouchDetector(hand_touch_margin_px=35.0)
    conceal_tracker = ObjectConcealmentTracker(
        near_body_stable_frames=5,
        near_body_boost_score=0.85,
        sticky_suspicious=True,
    )

    tracks = [{"track_id": 1, "box_xyxy": [150.0, 120.0, 310.0, 520.0]}]
    poses = {1: _make_person_pose(wrist_xy=(225, 255))}

    # Frame 1-2: Bottle starts at its initial shelf position outside the person's body
    dets_shelf = [
        {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
        {"box_xyxy": [420.0, 230.0, 460.0, 300.0], "confidence": 0.85, "class_id": 39, "class_name": "bottle"},
    ]
    for f in range(2):
        t_res = touch_detector.detect_touches(dets_shelf, tracks, poses, frame_shape=(720, 1280))
        c_res = conceal_tracker.update(tracks, t_res, poses, frame_shape=(720, 1280), current_time=float(f))
        assert c_res["concealed_objects"] == []

    # Frame 3: Bottle is grabbed toward the person
    dets_grab = [
        {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
        {"box_xyxy": [320.0, 225.0, 360.0, 295.0], "confidence": 0.85, "class_id": 39, "class_name": "bottle"},
    ]
    t_res = touch_detector.detect_touches(dets_grab, tracks, poses, frame_shape=(720, 1280))
    conceal_tracker.update(tracks, t_res, poses, frame_shape=(720, 1280), current_time=2.0)

    # Frames 4-9: Bottle stays stable against person's torso
    dets_near_body = [
        {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
        {"box_xyxy": [210.0, 220.0, 250.0, 290.0], "confidence": 0.85, "class_id": 39, "class_name": "bottle"},
    ]
    for f in range(3, 9):
        t_res = touch_detector.detect_touches(dets_near_body, tracks, poses, frame_shape=(720, 1280))
        c_res = conceal_tracker.update(tracks, t_res, poses, frame_shape=(720, 1280), current_time=float(f))

    assert len(c_res["concealed_objects"]) == 1
    assert c_res["concealed_objects"][0]["reason"] == "near_body_stable"
    assert c_res["person_contexts"][1]["concealment_boosts"]["clothing_score"] >= 0.85


def test_stationary_object_at_initial_position_stays_normal():
    """An object remaining at its initial position stays Normal even if person stands nearby."""
    touch_detector = ObjectTouchDetector(hand_touch_margin_px=35.0)
    conceal_tracker = ObjectConcealmentTracker(near_body_stable_frames=4)

    tracks = [{"track_id": 1, "box_xyxy": [150.0, 120.0, 310.0, 520.0]}]
    poses = {1: _make_person_pose(wrist_xy=(225, 255))}
    dets = [
        {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
        {"box_xyxy": [210.0, 220.0, 250.0, 290.0], "confidence": 0.85, "class_id": 39, "class_name": "bottle"},
    ]
    for f in range(10):
        t_res = touch_detector.detect_touches(dets, tracks, poses, frame_shape=(720, 1280))
        c_res = conceal_tracker.update(tracks, t_res, poses, frame_shape=(720, 1280), current_time=float(f))
        assert c_res["concealed_objects"] == []


def test_sticky_suspicious_never_reverts_to_normal():
    """Once a track becomes suspicious, it stays latched Suspicious even after concealment hold expires."""
    import tempfile, os, numpy as np
    from database.database import DatabaseManager
    from core.false_alert_filter import FalseAlertFilter
    from core.alert_manager import AlertManager

    touch_detector = ObjectTouchDetector(hand_touch_margin_px=35.0)
    conceal_tracker = ObjectConcealmentTracker(
        min_touch_frames=2,
        disappear_confirm_frames=2,
        concealment_hold_frames=3,
        sticky_suspicious=True,
    )
    classifier = KinematicRuleBehaviorClassifier(pose_only_max_score=0.55)
    flt = FalseAlertFilter(
        window_size=5,
        activation_threshold=0.60,
        deactivation_threshold=0.35,
        cooldown_seconds=3.0,
        min_interaction_frames=2,
        sticky_active=True,
    )

    fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    try:
        db = DatabaseManager(db_path=db_path, schema_path="database/schema.sql")
        thresholds = {
            "behaviors": {
                "pocket_concealment": {"name": "Pocket Concealment", "threshold": 0.65, "enabled": True},
                "under_clothing_concealment": {"name": "Under-Clothing Concealment", "threshold": 0.65, "enabled": True},
                "backpack_concealment": {"name": "Backpack Concealment", "threshold": 0.68, "enabled": True},
                "handbag_concealment": {"name": "Handbag Concealment", "threshold": 0.68, "enabled": True},
            },
            "object_concealment": {"sticky_suspicious": True},
        }
        alert_mgr = AlertManager(db_manager=db, thresholds_config=thresholds, sticky_suspicious=True)

        tracks = [{"track_id": 7, "box_xyxy": [150.0, 120.0, 310.0, 520.0]}]
        poses = {7: _make_person_pose(wrist_xy=(225, 255))}
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        dets_with_bottle = [
            {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
            {"box_xyxy": [210.0, 220.0, 250.0, 290.0], "confidence": 0.85, "class_id": 39, "class_name": "bottle"},
        ]
        dets_empty = [
            {"box_xyxy": [150.0, 120.0, 310.0, 520.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
        ]

        # Touch bottle for 2 frames, then hide it
        for f in range(2):
            t_res = touch_detector.detect_touches(dets_with_bottle, tracks, poses, frame_shape=(720, 1280))
            conceal_tracker.update(tracks, t_res, poses, frame_shape=(720, 1280), current_time=float(f))

        for f in range(2, 30):
            t_res = touch_detector.detect_touches(dets_empty, tracks, poses, frame_shape=(720, 1280))
            c_res = conceal_tracker.update(tracks, t_res, poses, frame_shape=(720, 1280), current_time=float(f))
            ctx = c_res["person_contexts"][7]
            # Even long after concealment_hold_frames=3, sticky suspicion stays latched
            scores = classifier.evaluate(7, [poses[7]] * 4, touch_context=ctx)
            verdicts = flt.process(7, scores, current_time=float(f))
            alert_mgr.process_verdicts("cam0", 7, tracks[0]["box_xyxy"], verdicts, frame, timestamp=float(f))

        assert 7 in alert_mgr.active_alerts
        assert alert_mgr.active_alerts[7]["is_sticky"] is True
        assert c_res["person_contexts"][7]["is_sticky_suspicious"] is True
    finally:
        if os.path.exists(db_path):
            try:
                os.remove(db_path)
            except Exception:
                pass

"""Unit tests for Hand <-> Object and Object <-> Object Touch Detection."""
import numpy as np
from core.object_touch_detector import (
    ObjectTouchDetector,
    point_to_box_distance,
    box_to_box_distance,
)
from core.overlay import VideoOverlayRenderer


def test_geometry_helpers():
    # Point inside box -> 0 distance
    dist, cx, cy = point_to_box_distance(50.0, 50.0, [10.0, 10.0, 100.0, 100.0])
    assert dist == 0.0
    assert (cx, cy) == (50.0, 50.0)

    # Point outside right edge -> 20px away
    dist, cx, cy = point_to_box_distance(120.0, 50.0, [10.0, 10.0, 100.0, 100.0])
    assert dist == 20.0
    assert (cx, cy) == (100.0, 50.0)

    # Overlapping boxes -> 0 distance, positive IoU
    bdist, iou, _, _ = box_to_box_distance([0, 0, 100, 100], [50, 50, 150, 150])
    assert bdist == 0.0
    assert iou > 0.0

    # Disjoint boxes 10px apart horizontally
    bdist, iou, pa, pb = box_to_box_distance([0, 0, 50, 50], [60, 0, 100, 50])
    assert bdist == 10.0
    assert iou == 0.0
    assert pa[0] == 50.0 and pb[0] == 60.0


def test_hand_touches_object():
    detector = ObjectTouchDetector(hand_touch_margin_px=30.0, hand_touch_margin_ratio=0.0)

    raw_detections = [
        {"box_xyxy": [100.0, 100.0, 300.0, 500.0], "confidence": 0.9, "class_id": 0, "class_name": "person"},
        {"box_xyxy": [250.0, 260.0, 310.0, 360.0], "confidence": 0.85, "class_id": 39, "class_name": "bottle"},
        {"box_xyxy": [500.0, 100.0, 560.0, 180.0], "confidence": 0.80, "class_id": 73, "class_name": "book"},
    ]
    tracks = [{"track_id": 1, "box_xyxy": [100.0, 100.0, 300.0, 500.0]}]
    poses = {
        1: {
            "has_pose": True,
            "landmarks": {
                "left_shoulder": {"px": 150, "py": 160, "visibility": 0.9},
                "right_shoulder": {"px": 240, "py": 160, "visibility": 0.9},
                "right_elbow": {"px": 245, "py": 230, "visibility": 0.9},
                "right_wrist": {"px": 260, "py": 290, "visibility": 0.9},
                "right_index": {"px": 275, "py": 300, "visibility": 0.9},
            },
        }
    }

    res = detector.detect_touches(raw_detections, tracks, poses, frame_shape=(720, 1280))
    assert len(res["objects"]) == 2
    assert len(res["hand_object_touches"]) == 1
    assert res["hand_object_touches"][0]["object_class"] == "bottle"
    assert res["hand_object_touches"][0]["track_id"] == 1
    assert res["hand_object_touches"][0]["hand"] == "right"
    assert len(res["touched_objects"]) == 1
    assert res["touched_objects"][0]["class_name"] == "bottle"
    assert "Person #1 (R.Hand)" in res["touched_objects"][0]["touched_by"]


def test_object_touches_object_and_ignores_duplicates():
    detector = ObjectTouchDetector(object_touch_margin_px=15.0, same_object_iou_threshold=0.70)

    raw_detections = [
        {"box_xyxy": [100.0, 200.0, 160.0, 300.0], "confidence": 0.82, "class_id": 39, "class_name": "bottle"},
        {"box_xyxy": [155.0, 210.0, 260.0, 350.0], "confidence": 0.88, "class_id": 24, "class_name": "backpack"},
        # Duplicate label for the same backpack (very high IoU) -> must NOT trigger self-touch
        {"box_xyxy": [156.0, 211.0, 259.0, 349.0], "confidence": 0.61, "class_id": 26, "class_name": "handbag"},
        # Background furniture must be ignored
        {"box_xyxy": [90.0, 190.0, 350.0, 450.0], "confidence": 0.90, "class_id": 60, "class_name": "dining table"},
    ]

    res = detector.detect_touches(raw_detections, tracks=[], poses_by_track={}, frame_shape=(720, 1280))
    # dining table ignored -> 3 objects remain
    assert len(res["objects"]) == 3
    # bottle touches backpack AND bottle touches handbag, but backpack <-> handbag suppressed by IoU >= 0.70
    pairs = {tuple(sorted((t["object_a_class"], t["object_b_class"]))) for t in res["object_object_touches"]}
    assert ("backpack", "bottle") in pairs
    assert ("backpack", "handbag") not in pairs


def test_min_touch_frames_and_overlay_render():
    detector = ObjectTouchDetector(object_touch_margin_px=10.0, min_touch_frames=2)
    raw_detections = [
        {"box_xyxy": [100.0, 100.0, 150.0, 180.0], "confidence": 0.9, "class_id": 39, "class_name": "bottle"},
        {"box_xyxy": [145.0, 110.0, 220.0, 210.0], "confidence": 0.9, "class_id": 67, "class_name": "cell phone"},
    ]

    # Frame 1: below min_touch_frames=2
    res1 = detector.detect_touches(raw_detections, [], {}, frame_shape=(480, 640))
    assert len(res1["object_object_touches"]) == 0
    assert len(res1["touched_objects"]) == 0

    # Frame 2: confirmed
    res2 = detector.detect_touches(raw_detections, [], {}, frame_shape=(480, 640))
    assert len(res2["object_object_touches"]) == 1
    assert len(res2["touched_objects"]) == 2

    # Overlay rendering succeeds without error
    renderer = VideoOverlayRenderer()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = renderer.render(frame=frame, tracks=[], active_alerts={}, fps=30.0, touch_result=res2)
    assert out.shape == (480, 640, 3)
    assert np.any(out > 0)

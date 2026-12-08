"""Object Touch Detection Module (Hand/Person <-> Object and Object <-> Object)."""
import math
import logging
from typing import Dict, Any, List, Optional, Tuple, Set

logger = logging.getLogger("VisShopAI.ObjectTouchDetector")

DEFAULT_IGNORED_CLASSES = {
    "person",
    "chair",
    "couch",
    "bed",
    "dining table",
    "bench",
    "toilet",
    "tv",
    "refrigerator",
    "oven",
    "sink",
    "train",
    "bus",
    "truck",
    "car",
    "motorcycle",
    "airplane",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
}


def point_to_box_distance(
    px: float, py: float, box_xyxy: List[float]
) -> Tuple[float, float, float]:
    """
    Computes the Euclidean distance from a 2D point to an axis-aligned bounding box.
    Returns (distance_px, closest_x, closest_y). Distance is 0.0 if inside the box.
    """
    x1, y1, x2, y2 = box_xyxy
    cx = min(max(px, x1), x2)
    cy = min(max(py, y1), y2)
    dist = math.hypot(px - cx, py - cy)
    return dist, cx, cy


def box_to_box_distance(
    box_a: List[float], box_b: List[float]
) -> Tuple[float, float, Tuple[float, float], Tuple[float, float]]:
    """
    Computes edge-to-edge distance, IoU, and closest contact points between two boxes.
    Returns:
        (distance_px, iou, point_on_a, point_on_b)
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    if ix2 >= ix1 and iy2 >= iy1:
        inter_area = (ix2 - ix1) * (iy2 - iy1)
        union_area = area_a + area_b - inter_area
        iou = inter_area / union_area if union_area > 0 else 0.0
        contact = ((ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0)
        return 0.0, iou, contact, contact

    # Disjoint boxes: find closest X and Y points on edges
    if ax2 < bx1:
        pax, pbx = ax2, bx1
    elif bx2 < ax1:
        pax, pbx = ax1, bx2
    else:
        mid_x = (max(ax1, bx1) + min(ax2, bx2)) / 2.0
        pax = pbx = mid_x

    if ay2 < by1:
        pay, pby = ay2, by1
    elif by2 < ay1:
        pay, pby = ay1, by2
    else:
        mid_y = (max(ay1, by1) + min(ay2, by2)) / 2.0
        pay = pby = mid_y

    dist = math.hypot(pax - pbx, pay - pby)
    return dist, 0.0, (pax, pay), (pbx, pby)


class ObjectTouchDetector:
    """
    Detects which detected objects are being touched by:
    1. A tracked person's hand/wrist keypoints (Hand <-> Object)
    2. Another detected object (Object <-> Object)
    """

    def __init__(
        self,
        enabled: bool = True,
        hand_touch_margin_px: float = 35.0,
        hand_touch_margin_ratio: float = 0.04,
        object_touch_margin_px: float = 15.0,
        min_hand_visibility: float = 0.25,
        same_object_iou_threshold: float = 0.70,
        min_touch_frames: int = 1,
        ignored_classes: Optional[List[str]] = None,
    ):
        self.enabled = enabled
        self.hand_touch_margin_px = float(hand_touch_margin_px)
        self.hand_touch_margin_ratio = float(hand_touch_margin_ratio)
        self.object_touch_margin_px = float(object_touch_margin_px)
        self.min_hand_visibility = float(min_hand_visibility)
        self.same_object_iou_threshold = float(same_object_iou_threshold)
        self.min_touch_frames = max(1, int(min_touch_frames))

        if ignored_classes is not None:
            self.ignored_classes: Set[str] = {c.lower() for c in ignored_classes} | {"person"}
        else:
            self.ignored_classes = set(DEFAULT_IGNORED_CLASSES)

        self._touch_streaks: Dict[Tuple[Any, ...], int] = {}

    def _extract_hand_points(
        self,
        pose_data: Dict[str, Any],
        person_bbox: Optional[List[float]] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, List[Tuple[float, float]]]:
        """Extracts valid left and right hand keypoints (px, py) from pose landmarks."""
        hands: Dict[str, List[Tuple[float, float]]] = {"left": [], "right": []}
        if not pose_data or not pose_data.get("has_pose"):
            return hands

        lm = pose_data.get("landmarks", {})

        # Verify pose belongs approximately to this person's bbox when available
        if person_bbox is not None:
            px1, py1, px2, py2 = person_bbox
            pw = max(1.0, px2 - px1)
            ph = max(1.0, py2 - py1)
            ref_pts = [
                lm.get("left_shoulder"),
                lm.get("right_shoulder"),
                lm.get("nose"),
            ]
            valid_refs = [p for p in ref_pts if p and p.get("visibility", 0.0) >= self.min_hand_visibility]
            if valid_refs:
                inside_any = any(
                    (px1 - 0.3 * pw) <= float(p.get("px", 0.0)) <= (px2 + 0.3 * pw)
                    and (py1 - 0.3 * ph) <= float(p.get("py", 0.0)) <= (py2 + 0.3 * ph)
                    for p in valid_refs
                )
                if not inside_any:
                    return hands

        fw = frame_shape[1] if frame_shape else None
        fh = frame_shape[0] if frame_shape else None

        for side in ("left", "right"):
            pts: List[Tuple[float, float]] = []
            for kp in (f"{side}_index", f"{side}_thumb", f"{side}_pinky", f"{side}_wrist"):
                p = lm.get(kp)
                if not p:
                    continue
                if float(p.get("visibility", 1.0)) < self.min_hand_visibility:
                    continue
                if "px" in p and "py" in p:
                    hx, hy = float(p["px"]), float(p["py"])
                elif fw and fh:
                    hx, hy = float(p["x"]) * fw, float(p["y"]) * fh
                else:
                    continue
                pts.append((hx, hy))

            # Add estimated palm center extending slightly beyond wrist along forearm
            wrist = lm.get(f"{side}_wrist")
            elbow = lm.get(f"{side}_elbow")
            if (
                wrist
                and elbow
                and float(wrist.get("visibility", 1.0)) >= self.min_hand_visibility
                and float(elbow.get("visibility", 1.0)) >= self.min_hand_visibility
                and "px" in wrist
                and "px" in elbow
            ):
                wx, wy = float(wrist["px"]), float(wrist["py"])
                ex, ey = float(elbow["px"]), float(elbow["py"])
                palm_x = wx + 0.22 * (wx - ex)
                palm_y = wy + 0.22 * (wy - ey)
                if fw and fh:
                    palm_x = max(0.0, min(float(fw - 1), palm_x))
                    palm_y = max(0.0, min(float(fh - 1), palm_y))
                pts.append((palm_x, palm_y))

            hands[side] = pts

        return hands

    def detect_touches(
        self,
        raw_detections: List[Dict[str, Any]],
        tracks: List[Dict[str, Any]],
        poses_by_track: Dict[int, Dict[str, Any]],
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates all detected objects for contact with tracked hands/persons
        and with other detected objects.

        Returns:
            {
                "objects": List[Dict[str, Any]],
                "touched_objects": List[Dict[str, Any]],
                "hand_object_touches": List[Dict[str, Any]],
                "object_object_touches": List[Dict[str, Any]],
            }
        """
        # Filter non-person, non-ignored objects
        objects: List[Dict[str, Any]] = []
        for det in raw_detections:
            cls_name = str(det.get("class_name", "")).strip()
            if not cls_name or cls_name.lower() in self.ignored_classes:
                continue
            obj_copy = dict(det)
            obj_copy["object_index"] = len(objects)
            obj_copy["is_touched"] = False
            obj_copy["touched_by"] = []
            objects.append(obj_copy)

        if not self.enabled or not objects:
            self._touch_streaks.clear()
            return {
                "objects": objects,
                "touched_objects": [],
                "hand_object_touches": [],
                "object_object_touches": [],
            }

        frame_diag = math.hypot(frame_shape[1], frame_shape[0]) if frame_shape else 0.0
        effective_hand_margin = max(
            self.hand_touch_margin_px,
            frame_diag * self.hand_touch_margin_ratio,
        )

        active_keys: Set[Tuple[Any, ...]] = set()
        candidate_hand_touches: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
        candidate_obj_touches: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

        # 1. Hand/Person <-> Object touch detection
        for track in tracks:
            tid = track["track_id"]
            p_box = track.get("box_xyxy")
            pose_data = poses_by_track.get(tid)
            if not pose_data:
                continue

            hands = self._extract_hand_points(pose_data, person_bbox=p_box, frame_shape=frame_shape)

            for side, hand_pts in hands.items():
                if not hand_pts:
                    continue

                for obj_idx, obj in enumerate(objects):
                    o_box = obj["box_xyxy"]
                    best_dist = float("inf")
                    best_hand_pt = hand_pts[0]
                    best_contact_pt = hand_pts[0]

                    for hx, hy in hand_pts:
                        dist, cx, cy = point_to_box_distance(hx, hy, o_box)
                        if dist < best_dist:
                            best_dist = dist
                            best_hand_pt = (hx, hy)
                            best_contact_pt = (cx, cy)

                    if best_dist <= effective_hand_margin:
                        prox_score = 1.0 - (best_dist / (effective_hand_margin + 1e-6)) * 0.45
                        touch_score = round(min(1.0, max(0.0, prox_score)), 3)
                        key = ("hand", tid, side, obj["class_name"])
                        active_keys.add(key)
                        candidate_hand_touches.append((
                            key,
                            {
                                "type": "hand_object",
                                "track_id": tid,
                                "hand": side,
                                "hand_label": "L.Hand" if side == "left" else "R.Hand",
                                "hand_point": (round(best_hand_pt[0], 1), round(best_hand_pt[1], 1)),
                                "contact_point": (round(best_contact_pt[0], 1), round(best_contact_pt[1], 1)),
                                "object_index": obj_idx,
                                "object_class": obj["class_name"],
                                "object_box": o_box,
                                "object_confidence": round(float(obj.get("confidence", 0.0)), 3),
                                "distance_px": round(best_dist, 1),
                                "touch_score": touch_score,
                            },
                        ))

        # 2. Object <-> Object touch detection
        n_objs = len(objects)
        for i in range(n_objs):
            obj_a = objects[i]
            for j in range(i + 1, n_objs):
                obj_b = objects[j]
                dist_px, iou, pt_a, pt_b = box_to_box_distance(obj_a["box_xyxy"], obj_b["box_xyxy"])

                # Ignore likely duplicate YOLO labels on the same physical object
                if iou >= self.same_object_iou_threshold:
                    continue

                if dist_px <= self.object_touch_margin_px:
                    pair_names = tuple(sorted((obj_a["class_name"], obj_b["class_name"])))
                    key = ("obj", pair_names[0], pair_names[1], i, j)
                    active_keys.add(key)
                    contact_mid = ((pt_a[0] + pt_b[0]) / 2.0, (pt_a[1] + pt_b[1]) / 2.0)
                    candidate_obj_touches.append((
                        key,
                        {
                            "type": "object_object",
                            "object_a_index": i,
                            "object_a_class": obj_a["class_name"],
                            "object_a_box": obj_a["box_xyxy"],
                            "object_b_index": j,
                            "object_b_class": obj_b["class_name"],
                            "object_b_box": obj_b["box_xyxy"],
                            "point_a": (round(pt_a[0], 1), round(pt_a[1], 1)),
                            "point_b": (round(pt_b[0], 1), round(pt_b[1], 1)),
                            "contact_point": (round(contact_mid[0], 1), round(contact_mid[1], 1)),
                            "distance_px": round(dist_px, 1),
                            "iou": round(iou, 3),
                        },
                    ))

        # Update temporal streaks and prune inactive keys
        new_streaks: Dict[Tuple[Any, ...], int] = {}
        for key in active_keys:
            new_streaks[key] = self._touch_streaks.get(key, 0) + 1
        self._touch_streaks = new_streaks

        confirmed_hand_touches: List[Dict[str, Any]] = []
        for key, evt in candidate_hand_touches:
            if self._touch_streaks.get(key, 0) >= self.min_touch_frames:
                confirmed_hand_touches.append(evt)
                obj = objects[evt["object_index"]]
                obj["is_touched"] = True
                label = f"Person #{evt['track_id']} ({evt['hand_label']})"
                if label not in obj["touched_by"]:
                    obj["touched_by"].append(label)

        confirmed_obj_touches: List[Dict[str, Any]] = []
        for key, evt in candidate_obj_touches:
            if self._touch_streaks.get(key, 0) >= self.min_touch_frames:
                confirmed_obj_touches.append(evt)
                obj_a = objects[evt["object_a_index"]]
                obj_b = objects[evt["object_b_index"]]
                obj_a["is_touched"] = True
                obj_b["is_touched"] = True
                if obj_b["class_name"] not in obj_a["touched_by"]:
                    obj_a["touched_by"].append(obj_b["class_name"])
                if obj_a["class_name"] not in obj_b["touched_by"]:
                    obj_b["touched_by"].append(obj_a["class_name"])

        touched_objects = [o for o in objects if o["is_touched"]]

        return {
            "objects": objects,
            "touched_objects": touched_objects,
            "hand_object_touches": confirmed_hand_touches,
            "object_object_touches": confirmed_obj_touches,
        }

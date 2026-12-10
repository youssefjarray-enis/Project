"""Object Interaction & Concealment Tracker.

Tracks detected retail objects across frames with their initial scene position,
links them to tracked persons, and evaluates two high-precision theft/concealment criteria:
1. Object moved from its initial position, brought near the person's body, and remains
   stable against/with the body -> Suspicious (otherwise Normal).
2. Object touched or moved near the body and then disappears / gets hidden -> Suspicious.

Once a person triggers a suspicious state (with sticky_suspicious enabled), they stay
latched in Suspicious for the remainder of their track.
"""

import math
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple, Set

logger = logging.getLogger("VisShopAI.ConcealmentTracker")

BAG_CLASSES = {"backpack", "handbag", "suitcase"}

SCORE_KEY_TO_BEHAVIOR = {
    "pocket_score": "pocket_concealment",
    "clothing_score": "under_clothing_concealment",
    "backpack_score": "backpack_concealment",
    "handbag_score": "handbag_concealment",
}


def _box_iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _boxes_overlap_with_margin(
    inner_box: List[float],
    outer_box: List[float],
    margin_ratio: float = 0.15,
) -> bool:
    ox1, oy1, ox2, oy2 = outer_box
    ow = max(1.0, ox2 - ox1)
    oh = max(1.0, oy2 - oy1)
    expanded = [
        ox1 - ow * margin_ratio,
        oy1 - oh * margin_ratio,
        ox2 + ow * margin_ratio,
        oy2 + oh * margin_ratio,
    ]
    cx = (inner_box[0] + inner_box[2]) / 2.0
    cy = (inner_box[1] + inner_box[3]) / 2.0
    if expanded[0] <= cx <= expanded[2] and expanded[1] <= cy <= expanded[3]:
        return True
    return _box_iou(inner_box, expanded) > 0.0


def _person_body_core(person_box: List[float]) -> List[float]:
    """Returns inner torso/hip region of a person bbox (excludes extended arms/background edges)."""
    px1, py1, px2, py2 = person_box
    pw = max(1.0, px2 - px1)
    ph = max(1.0, py2 - py1)
    return [
        px1 + 0.12 * pw,
        py1 + 0.15 * ph,
        px2 - 0.12 * pw,
        py2 - 0.22 * ph,
    ]


@dataclass
class TrackedObject:
    object_id: int
    class_name: str
    box_xyxy: List[float]
    initial_box: List[float]
    confidence: float
    first_seen_frame: int
    last_seen_frame: int
    last_seen_time: float
    missing_frames: int = 0
    started_inside_tracks: Set[int] = field(default_factory=set)
    near_body_frames: Dict[int, int] = field(default_factory=dict)
    last_rel_offset: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    touched_by_tracks: Set[int] = field(default_factory=set)
    touched_bag_type: Optional[str] = None


@dataclass
class TouchedItemMemory:
    track_id: int
    object_id: int
    class_name: str
    last_box: List[float]
    last_hand: str
    first_touch_frame: int
    last_touch_frame: int
    last_touch_time: float
    touch_frames: int = 1
    was_overlapping_person: bool = False
    moved_from_initial: bool = False
    touched_bag_type: Optional[str] = None
    concealed_since_frame: Optional[int] = None
    concealed_behavior_key: Optional[str] = None
    concealed_score: float = 0.0
    reason: str = "hidden"


class ObjectConcealmentTracker:
    """
    Correlates object initial positions, near-body stability, hand-object touch events,
    and subsequent object disappearance to flag theft/concealment suspicion.
    """

    def __init__(
        self,
        enabled: bool = True,
        min_touch_frames: int = 2,
        disappear_confirm_frames: int = 4,
        max_touch_gap_frames: int = 45,
        concealment_hold_frames: int = 15,
        concealment_boost_score: float = 0.90,
        object_match_iou: float = 0.20,
        max_object_memory_frames: int = 90,
        min_move_from_init_px: float = 25.0,
        min_move_from_init_diag_ratio: float = 0.45,
        near_body_stable_frames: int = 8,
        near_body_stability_tol: float = 0.15,
        near_body_boost_score: float = 0.85,
        sticky_suspicious: bool = True,
    ):
        self.enabled = bool(enabled)
        self.min_touch_frames = max(1, int(min_touch_frames))
        self.disappear_confirm_frames = max(1, int(disappear_confirm_frames))
        self.max_touch_gap_frames = max(5, int(max_touch_gap_frames))
        self.concealment_hold_frames = max(3, int(concealment_hold_frames))
        self.concealment_boost_score = float(concealment_boost_score)
        self.object_match_iou = float(object_match_iou)
        self.max_object_memory_frames = max(30, int(max_object_memory_frames))
        self.min_move_from_init_px = float(min_move_from_init_px)
        self.min_move_from_init_diag_ratio = float(min_move_from_init_diag_ratio)
        self.near_body_stable_frames = max(2, int(near_body_stable_frames))
        self.near_body_stability_tol = float(near_body_stability_tol)
        self.near_body_boost_score = float(near_body_boost_score)
        self.sticky_suspicious = bool(sticky_suspicious)

        self._frame_idx: int = 0
        self._next_object_id: int = 1
        self.tracked_objects: Dict[int, TrackedObject] = {}
        self.person_touches: Dict[Tuple[int, int], TouchedItemMemory] = {}
        self.sticky_suspicious_tracks: Dict[int, Dict[str, Any]] = {}

    def _has_moved_from_initial(self, tobj: TrackedObject) -> bool:
        """Returns True if the object displaced significantly from where it was initially seen."""
        box = tobj.box_xyxy
        init = tobj.initial_box
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        icx = (init[0] + init[2]) / 2.0
        icy = (init[1] + init[3]) / 2.0
        diag = max(20.0, math.hypot(box[2] - box[0], box[3] - box[1]))
        disp = math.hypot(cx - icx, cy - icy)
        min_disp = max(self.min_move_from_init_px, self.min_move_from_init_diag_ratio * diag)
        return disp >= min_disp and _box_iou(box, init) < 0.60

    def _match_objects(
        self,
        objects: List[Dict[str, Any]],
        tracks_by_id: Dict[int, Dict[str, Any]],
        current_time: float,
    ) -> Dict[int, int]:
        """Assigns persistent object_ids to current-frame objects; returns obj_index -> object_id."""
        idx_to_id: Dict[int, int] = {}
        matched_obj_ids = set()

        # Pass 1: greedy best-first matching within same class (stationary matches claim IDs first)
        candidates: List[Tuple[float, int, int]] = []
        for obj_idx, det in enumerate(objects):
            cls_name = str(det.get("class_name", "")).lower()
            box = det["box_xyxy"]
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            diag = max(20.0, math.hypot(box[2] - box[0], box[3] - box[1]))

            for oid, tobj in self.tracked_objects.items():
                if tobj.class_name != cls_name:
                    continue
                iou = _box_iou(box, tobj.box_xyxy)
                tcx = (tobj.box_xyxy[0] + tobj.box_xyxy[2]) / 2.0
                tcy = (tobj.box_xyxy[1] + tobj.box_xyxy[3]) / 2.0
                dist = math.hypot(cx - tcx, cy - tcy)
                dist_ratio = dist / diag

                if iou >= self.object_match_iou or dist <= max(2.5 * diag, 140.0):
                    score = iou * 2.0 + max(0.0, 1.0 - dist_ratio / 3.0)
                    candidates.append((score, obj_idx, oid))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, obj_idx, oid in candidates:
            if obj_idx in idx_to_id or oid in matched_obj_ids:
                continue
            det = objects[obj_idx]
            matched_obj_ids.add(oid)
            idx_to_id[obj_idx] = oid
            tobj = self.tracked_objects[oid]
            tobj.box_xyxy = list(det["box_xyxy"])
            tobj.confidence = float(det.get("confidence", tobj.confidence))
            tobj.last_seen_frame = self._frame_idx
            tobj.last_seen_time = current_time
            tobj.missing_frames = 0

        # Pass 2: high-IoU fallback for minor YOLO label flicker (e.g., bottle <-> cup)
        for obj_idx, det in enumerate(objects):
            if obj_idx in idx_to_id:
                continue
            cls_name = str(det.get("class_name", "")).lower()
            if cls_name in BAG_CLASSES:
                continue
            box = det["box_xyxy"]
            best_id = None
            best_iou = 0.50
            for oid, tobj in self.tracked_objects.items():
                if oid in matched_obj_ids or tobj.class_name in BAG_CLASSES:
                    continue
                iou = _box_iou(box, tobj.box_xyxy)
                if iou >= best_iou:
                    best_iou = iou
                    best_id = oid
            if best_id is not None:
                matched_obj_ids.add(best_id)
                idx_to_id[obj_idx] = best_id
                tobj = self.tracked_objects[best_id]
                tobj.box_xyxy = list(box)
                tobj.confidence = float(det.get("confidence", tobj.confidence))
                tobj.last_seen_frame = self._frame_idx
                tobj.last_seen_time = current_time
                tobj.missing_frames = 0

        # Create new TrackedObject entries for unmatched detections
        for obj_idx, det in enumerate(objects):
            if obj_idx in idx_to_id:
                continue
            oid = self._next_object_id
            self._next_object_id += 1
            cls_name = str(det.get("class_name", "")).lower()
            box = list(det["box_xyxy"])
            started_inside = {
                tid for tid, tr in tracks_by_id.items()
                if _boxes_overlap_with_margin(box, _person_body_core(tr["box_xyxy"]), margin_ratio=0.05)
            }
            self.tracked_objects[oid] = TrackedObject(
                object_id=oid,
                class_name=cls_name,
                box_xyxy=box,
                initial_box=list(box),
                confidence=float(det.get("confidence", 0.0)),
                first_seen_frame=self._frame_idx,
                last_seen_frame=self._frame_idx,
                last_seen_time=current_time,
                missing_frames=0,
                started_inside_tracks=started_inside,
            )
            idx_to_id[obj_idx] = oid

        # Increment missing_frames for unmatched objects and prune very stale ones
        stale_ids = []
        for oid, tobj in self.tracked_objects.items():
            if oid not in matched_obj_ids and tobj.last_seen_frame < self._frame_idx:
                tobj.missing_frames += 1
                if tobj.missing_frames > self.max_object_memory_frames:
                    stale_ids.append(oid)
        for oid in stale_ids:
            del self.tracked_objects[oid]

        return idx_to_id

    def _infer_concealment_behavior(
        self,
        obj_box: List[float],
        touched_bag_type: Optional[str],
        person_box: List[float],
        pose_data: Optional[Dict[str, Any]],
        detected_bags: List[Dict[str, Any]],
    ) -> str:
        """Determines which concealment behavior best explains the object placement/hiding."""
        if touched_bag_type == "backpack":
            return "backpack_score"
        if touched_bag_type in ("handbag", "suitcase"):
            return "handbag_score"

        # Check overlap with nearby bags
        for bag in detected_bags:
            b_type = str(bag.get("class_name", "")).lower()
            b_box = bag.get("box_xyxy", [0, 0, 0, 0])
            if _boxes_overlap_with_margin(obj_box, b_box, margin_ratio=0.25):
                return "backpack_score" if b_type == "backpack" else "handbag_score"

        # Use pose landmarks if available
        obj_cy = (obj_box[1] + obj_box[3]) / 2.0
        if pose_data and pose_data.get("has_pose"):
            lm = pose_data.get("landmarks", {})
            ls = lm.get("left_shoulder")
            rs = lm.get("right_shoulder")
            lh = lm.get("left_hip")
            rh = lm.get("right_hip")
            if ls and rs and lh and rh:
                sh_y = (float(ls.get("py", 0.0)) + float(rs.get("py", 0.0))) / 2.0
                hp_y = (float(lh.get("py", 0.0)) + float(rh.get("py", 0.0))) / 2.0
                if sh_y > 0 and hp_y > sh_y:
                    if obj_cy <= sh_y + 0.15 * (hp_y - sh_y):
                        return "backpack_score"
                    if obj_cy >= hp_y - 0.20 * (hp_y - sh_y):
                        return "pocket_score"
                    return "clothing_score"

        # Fallback: vertical position inside person bounding box
        py1, py2 = person_box[1], person_box[3]
        ph = max(1.0, py2 - py1)
        rel_y = (obj_cy - py1) / ph
        if rel_y < 0.30:
            return "backpack_score"
        if rel_y < 0.60:
            return "clothing_score"
        return "pocket_score"

    def _is_near_frame_border(
        self,
        box: List[float],
        frame_shape: Optional[Tuple[int, int]],
        margin_px: float = 12.0,
    ) -> bool:
        if not frame_shape:
            return False
        fh, fw = frame_shape
        return (
            box[0] <= margin_px
            or box[1] <= margin_px
            or box[2] >= (fw - margin_px)
            or box[3] >= (fh - margin_px)
        )

    def _latch_sticky_suspicion(self, tid: int, evt: Dict[str, Any]):
        """Records permanent per-track suspicion state when sticky_suspicious is enabled."""
        if not self.sticky_suspicious:
            return
        existing = self.sticky_suspicious_tracks.get(tid)
        if existing is None:
            self.sticky_suspicious_tracks[tid] = {
                "behavior_score_key": evt["behavior_score_key"],
                "behavior_category": evt["behavior_category"],
                "confidence": evt["confidence"],
                "objects": [dict(evt)],
            }
        else:
            if evt["confidence"] >= existing["confidence"]:
                existing["behavior_score_key"] = evt["behavior_score_key"]
                existing["behavior_category"] = evt["behavior_category"]
                existing["confidence"] = evt["confidence"]
            known_ids = {o.get("object_id") for o in existing["objects"]}
            if evt.get("object_id") not in known_ids:
                existing["objects"].append(dict(evt))

    def update(
        self,
        tracks: List[Dict[str, Any]],
        touch_result: Dict[str, Any],
        poses_by_track: Dict[int, Dict[str, Any]],
        detected_bags: Optional[List[Dict[str, Any]]] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
        current_time: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Updates object tracking and per-person concealment state.
        Returns:
            {
                "person_contexts": Dict[int, Dict[str, Any]],
                "concealed_objects": List[Dict[str, Any]],
                "tracked_objects_count": int,
            }
        """
        self._frame_idx += 1
        bags = detected_bags or []
        objects = touch_result.get("objects", [])
        hand_touches = touch_result.get("hand_object_touches", [])
        obj_touches = touch_result.get("object_object_touches", [])

        tracks_by_id = {t["track_id"]: t for t in tracks}
        person_contexts: Dict[int, Dict[str, Any]] = {
            tid: {
                "has_active_touch": False,
                "has_recent_touch": False,
                "is_sticky_suspicious": False,
                "touched_objects": [],
                "concealed_objects": [],
                "concealment_boosts": {
                    "pocket_score": 0.0,
                    "clothing_score": 0.0,
                    "backpack_score": 0.0,
                    "handbag_score": 0.0,
                },
            }
            for tid in tracks_by_id
        }

        if not self.enabled:
            return {
                "person_contexts": person_contexts,
                "concealed_objects": [],
                "tracked_objects_count": 0,
            }

        idx_to_id = self._match_objects(objects, tracks_by_id, current_time)

        # Record bag <-> item contacts so item-in-bag concealment knows bag type
        item_to_bag_type: Dict[int, str] = {}
        for ot in obj_touches:
            idx_a = ot.get("object_a_index")
            idx_b = ot.get("object_b_index")
            cls_a = str(ot.get("object_a_class", "")).lower()
            cls_b = str(ot.get("object_b_class", "")).lower()
            if cls_a in BAG_CLASSES and cls_b not in BAG_CLASSES and idx_b in idx_to_id:
                item_to_bag_type[idx_to_id[idx_b]] = cls_a
            elif cls_b in BAG_CLASSES and cls_a not in BAG_CLASSES and idx_a in idx_to_id:
                item_to_bag_type[idx_to_id[idx_a]] = cls_b

        for oid, bag_type in item_to_bag_type.items():
            if oid in self.tracked_objects:
                self.tracked_objects[oid].touched_bag_type = bag_type

        # Record active hand <-> object touches
        for ht in hand_touches:
            tid = ht["track_id"]
            if tid not in tracks_by_id:
                continue
            obj_idx = ht["object_index"]
            cls_name = str(ht["object_class"]).lower()
            oid = idx_to_id.get(obj_idx)
            if oid is None:
                continue

            if cls_name in BAG_CLASSES:
                person_contexts[tid]["has_active_touch"] = True
                person_contexts[tid]["has_recent_touch"] = True
                if cls_name not in person_contexts[tid]["touched_objects"]:
                    person_contexts[tid]["touched_objects"].append(cls_name)
                continue

            tobj = self.tracked_objects.get(oid)
            if tobj is not None:
                tobj.touched_by_tracks.add(tid)

            pair = (tid, oid)
            p_box = tracks_by_id[tid]["box_xyxy"]
            o_box = list(ht["object_box"])
            moved_init = self._has_moved_from_initial(tobj) if tobj is not None else False

            if pair not in self.person_touches:
                self.person_touches[pair] = TouchedItemMemory(
                    track_id=tid,
                    object_id=oid,
                    class_name=cls_name,
                    last_box=o_box,
                    last_hand=ht["hand"],
                    first_touch_frame=self._frame_idx,
                    last_touch_frame=self._frame_idx,
                    last_touch_time=current_time,
                    touch_frames=1,
                    was_overlapping_person=_boxes_overlap_with_margin(o_box, p_box),
                    moved_from_initial=moved_init,
                    touched_bag_type=item_to_bag_type.get(oid),
                )
            else:
                mem = self.person_touches[pair]
                mem.last_box = o_box
                mem.last_hand = ht["hand"]
                mem.last_touch_frame = self._frame_idx
                mem.last_touch_time = current_time
                mem.touch_frames += 1
                mem.moved_from_initial = mem.moved_from_initial or moved_init
                mem.concealed_since_frame = None
                mem.concealed_behavior_key = None
                mem.concealed_score = 0.0
                if _boxes_overlap_with_margin(o_box, p_box):
                    mem.was_overlapping_person = True
                if oid in item_to_bag_type:
                    mem.touched_bag_type = item_to_bag_type[oid]

            person_contexts[tid]["has_active_touch"] = True
            person_contexts[tid]["has_recent_touch"] = True
            if cls_name not in person_contexts[tid]["touched_objects"]:
                person_contexts[tid]["touched_objects"].append(cls_name)

        all_concealed_events: List[Dict[str, Any]] = []
        emitted_track_obj_pairs: Set[Tuple[int, int]] = set()

        # Rule 1: Object moved from initial position, near person's body, and stays stable near body
        for oid, tobj in self.tracked_objects.items():
            if tobj.class_name in BAG_CLASSES or tobj.missing_frames > 0:
                continue

            moved_init = self._has_moved_from_initial(tobj)
            o_cx = (tobj.box_xyxy[0] + tobj.box_xyxy[2]) / 2.0
            o_cy = (tobj.box_xyxy[1] + tobj.box_xyxy[3]) / 2.0

            for tid, track in tracks_by_id.items():
                p_box = track["box_xyxy"]
                pw = max(1.0, p_box[2] - p_box[0])
                ph = max(1.0, p_box[3] - p_box[1])
                p_cx = (p_box[0] + p_box[2]) / 2.0
                p_cy = (p_box[1] + p_box[3]) / 2.0
                body_core = _person_body_core(p_box)

                near_core = _boxes_overlap_with_margin(tobj.box_xyxy, body_core, margin_ratio=0.08)
                near_carried_bag = any(
                    _boxes_overlap_with_margin(tobj.box_xyxy, b.get("box_xyxy", [0, 0, 0, 0]), margin_ratio=0.20)
                    and _boxes_overlap_with_margin(b.get("box_xyxy", [0, 0, 0, 0]), p_box, margin_ratio=0.15)
                    for b in bags
                )
                near_body = near_core or near_carried_bag

                rel_x = (o_cx - p_cx) / pw
                rel_y = (o_cy - p_cy) / ph

                # Must have moved from initial position AND not simply started inside person's torso
                # (unless the person also actively touched it and moved it into body/bag).
                eligible_origin = moved_init and (
                    tid not in tobj.started_inside_tracks or tid in tobj.touched_by_tracks
                )

                if near_body and eligible_origin:
                    prev_rel = tobj.last_rel_offset.get(tid)
                    if prev_rel is not None:
                        delta = math.hypot(rel_x - prev_rel[0], rel_y - prev_rel[1])
                        if delta <= self.near_body_stability_tol:
                            tobj.near_body_frames[tid] = tobj.near_body_frames.get(tid, 0) + 1
                        else:
                            tobj.near_body_frames[tid] = max(1, tobj.near_body_frames.get(tid, 0))
                    else:
                        tobj.near_body_frames[tid] = 1
                    tobj.last_rel_offset[tid] = (rel_x, rel_y)
                else:
                    tobj.near_body_frames[tid] = 0
                    tobj.last_rel_offset.pop(tid, None)

                # Create/update TouchedItemMemory if object moved near body so Rule 2 also tracks it if hidden later
                if near_body and moved_init and (tid, oid) not in self.person_touches:
                    self.person_touches[(tid, oid)] = TouchedItemMemory(
                        track_id=tid,
                        object_id=oid,
                        class_name=tobj.class_name,
                        last_box=list(tobj.box_xyxy),
                        last_hand="unknown",
                        first_touch_frame=self._frame_idx,
                        last_touch_frame=self._frame_idx,
                        last_touch_time=current_time,
                        touch_frames=1,
                        was_overlapping_person=True,
                        moved_from_initial=True,
                        touched_bag_type=tobj.touched_bag_type,
                    )
                elif near_body and moved_init and (tid, oid) in self.person_touches:
                    mem = self.person_touches[(tid, oid)]
                    mem.last_touch_frame = self._frame_idx
                    mem.last_touch_time = current_time
                    mem.was_overlapping_person = True
                    mem.moved_from_initial = True
                    mem.touch_frames = max(mem.touch_frames, tobj.near_body_frames.get(tid, 1))

                if tobj.near_body_frames.get(tid, 0) >= self.near_body_stable_frames:
                    b_key = self._infer_concealment_behavior(
                        obj_box=tobj.box_xyxy,
                        touched_bag_type=tobj.touched_bag_type,
                        person_box=p_box,
                        pose_data=poses_by_track.get(tid),
                        detected_bags=bags,
                    )
                    ctx = person_contexts[tid]
                    ctx["has_recent_touch"] = True
                    ctx["concealment_boosts"][b_key] = max(
                        ctx["concealment_boosts"][b_key],
                        self.near_body_boost_score,
                    )
                    evt = {
                        "track_id": tid,
                        "object_id": oid,
                        "object_class": tobj.class_name,
                        "behavior_score_key": b_key,
                        "behavior_category": SCORE_KEY_TO_BEHAVIOR[b_key],
                        "confidence": self.near_body_boost_score,
                        "last_box": list(tobj.box_xyxy),
                        "reason": "near_body_stable",
                    }
                    ctx["concealed_objects"].append(evt)
                    all_concealed_events.append(evt)
                    emitted_track_obj_pairs.add((tid, oid))
                    self._latch_sticky_suspicion(tid, evt)

        # Rule 2: Touched / body-proximate object disappears / is hidden ("caché")
        stale_pairs = []
        for pair, mem in self.person_touches.items():
            tid, oid = pair
            if tid not in tracks_by_id:
                continue

            p_box = tracks_by_id[tid]["box_xyxy"]
            tobj = self.tracked_objects.get(oid)

            if oid in item_to_bag_type:
                mem.touched_bag_type = item_to_bag_type[oid]

            # Object is currently visible
            if tobj is not None and tobj.missing_frames == 0:
                mem.last_box = list(tobj.box_xyxy)
                if _boxes_overlap_with_margin(mem.last_box, p_box):
                    mem.was_overlapping_person = True
                mem.concealed_since_frame = None
                mem.concealed_behavior_key = None
                mem.concealed_score = 0.0

                if (self._frame_idx - mem.last_touch_frame) <= self.max_touch_gap_frames:
                    person_contexts[tid]["has_recent_touch"] = True
                    if mem.class_name not in person_contexts[tid]["touched_objects"]:
                        person_contexts[tid]["touched_objects"].append(mem.class_name)
                continue

            # Object is missing -> check if it was hidden by this person
            missing_frames = tobj.missing_frames if tobj is not None else (self._frame_idx - mem.last_touch_frame)
            frames_since_touch = self._frame_idx - mem.last_touch_frame

            if (
                mem.concealed_since_frame is None
                and mem.touch_frames >= self.min_touch_frames
                and missing_frames >= self.disappear_confirm_frames
                and frames_since_touch <= self.max_touch_gap_frames
            ):
                if not self._is_near_frame_border(mem.last_box, frame_shape):
                    in_person = _boxes_overlap_with_margin(mem.last_box, p_box, margin_ratio=0.18)
                    in_bag = mem.touched_bag_type is not None or any(
                        _boxes_overlap_with_margin(mem.last_box, b.get("box_xyxy", [0, 0, 0, 0]), margin_ratio=0.25)
                        for b in bags
                    )
                    if in_person or in_bag or mem.was_overlapping_person:
                        behavior_key = self._infer_concealment_behavior(
                            obj_box=mem.last_box,
                            touched_bag_type=mem.touched_bag_type,
                            person_box=p_box,
                            pose_data=poses_by_track.get(tid),
                            detected_bags=bags,
                        )
                        mem.concealed_since_frame = self._frame_idx
                        mem.concealed_behavior_key = behavior_key
                        mem.concealed_score = self.concealment_boost_score

            if mem.concealed_since_frame is not None:
                age = self._frame_idx - mem.concealed_since_frame
                if age <= self.concealment_hold_frames and mem.concealed_behavior_key:
                    b_key = mem.concealed_behavior_key
                    ctx = person_contexts[tid]
                    ctx["has_recent_touch"] = True
                    ctx["concealment_boosts"][b_key] = max(
                        ctx["concealment_boosts"][b_key],
                        mem.concealed_score,
                    )
                    evt = {
                        "track_id": tid,
                        "object_id": oid,
                        "object_class": mem.class_name,
                        "behavior_score_key": b_key,
                        "behavior_category": SCORE_KEY_TO_BEHAVIOR[b_key],
                        "confidence": mem.concealed_score,
                        "last_box": list(mem.last_box),
                        "reason": "hidden",
                    }
                    if (tid, oid) not in emitted_track_obj_pairs:
                        ctx["concealed_objects"].append(evt)
                        all_concealed_events.append(evt)
                    self._latch_sticky_suspicion(tid, evt)
                elif age > self.concealment_hold_frames:
                    stale_pairs.append(pair)
            elif frames_since_touch > self.max_object_memory_frames:
                stale_pairs.append(pair)

        for pair in stale_pairs:
            self.person_touches.pop(pair, None)

        # Rule 3: Apply sticky suspicious latch so a flagged person never reverts to Normal
        if self.sticky_suspicious:
            for tid, sticky in self.sticky_suspicious_tracks.items():
                if tid not in person_contexts:
                    continue
                ctx = person_contexts[tid]
                ctx["is_sticky_suspicious"] = True
                ctx["has_recent_touch"] = True
                b_key = sticky["behavior_score_key"]
                ctx["concealment_boosts"][b_key] = max(
                    ctx["concealment_boosts"][b_key],
                    sticky["confidence"],
                )
                if not ctx["concealed_objects"] and sticky["objects"]:
                    ctx["concealed_objects"].extend(sticky["objects"])

        return {
            "person_contexts": person_contexts,
            "concealed_objects": all_concealed_events,
            "tracked_objects_count": len(self.tracked_objects),
        }

    def cleanup_old_tracks(self, active_track_ids: List[int]):
        """Removes touched-item and sticky suspicion memory for persons who left the scene."""
        active = set(active_track_ids)
        for pair in [p for p in self.person_touches if p[0] not in active]:
            del self.person_touches[pair]
        for tid in [t for t in self.sticky_suspicious_tracks if t not in active]:
            del self.sticky_suspicious_tracks[tid]
        for tobj in self.tracked_objects.values():
            for tid in [t for t in tobj.near_body_frames if t not in active]:
                del tobj.near_body_frames[tid]
                tobj.last_rel_offset.pop(tid, None)
            tobj.started_inside_tracks.intersection_update(active)
            tobj.touched_by_tracks.intersection_update(active)

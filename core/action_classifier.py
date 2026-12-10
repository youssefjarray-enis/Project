"""Stage 5: Modular Behavior Classification Engine with Object Interaction.

Implements spatial-temporal kinematic and object-interaction inference across four target behaviors:
1. Pocket Concealment
2. Under-clothing Concealment
3. Backpack Concealment
4. Handbag Concealment
"""

import abc
import math
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger("VisShopAI.ActionClassifier")

# Reference normalized torso height used to make proximity thresholds scale-invariant
REFERENCE_TORSO_HEIGHT = 0.35


def euclidean_dist(p1: Dict[str, float], p2: Dict[str, float], use_roi: bool = False) -> float:
    """Calculates 2D Euclidean distance between two landmarks."""
    kx = "roi_x" if use_roi and "roi_x" in p1 else "x"
    ky = "roi_y" if use_roi and "roi_y" in p1 else "y"
    return math.sqrt((p1[kx] - p2[kx]) ** 2 + (p1[ky] - p2[ky]) ** 2)


class BaseBehaviorClassifier(abc.ABC):
    """Abstract Base Class for behavior inference engines."""

    @abc.abstractmethod
    def evaluate(
        self,
        track_id: int,
        pose_history: List[Dict[str, Any]],
        detected_bags: Optional[List[Dict[str, Any]]] = None,
        touch_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """
        Evaluates temporal pose sequence and object interactions.
        Returns:
            {
                "pocket_score": float (0.0 - 1.0),
                "clothing_score": float (0.0 - 1.0),
                "backpack_score": float (0.0 - 1.0),
                "handbag_score": float (0.0 - 1.0)
            }
        """
        pass


class KinematicRuleBehaviorClassifier(BaseBehaviorClassifier):
    """
    Transparent, explainable spatial-temporal heuristic and object-interaction baseline.
    Analyzes torso-normalized joint proximities, hand dwell time, and bag interaction.
    """

    def __init__(
        self,
        pocket_hip_proximity: float = 0.20,
        clothing_torso_proximity: float = 0.22,
        backpack_shoulder_proximity: float = 0.28,
        handbag_flank_proximity: float = 0.25,
        min_dwell_frames: int = 4,
        min_dwell_by_behavior: Optional[Dict[str, int]] = None,
        enabled_behaviors: Optional[Dict[str, bool]] = None,
        pose_only_max_score: float = 0.55,
    ):
        self.pocket_hip_proximity = float(pocket_hip_proximity)
        self.clothing_torso_proximity = float(clothing_torso_proximity)
        self.backpack_shoulder_proximity = float(backpack_shoulder_proximity)
        self.handbag_flank_proximity = float(handbag_flank_proximity)
        self.min_dwell_frames = max(1, int(min_dwell_frames))
        self.min_dwell_by_behavior = dict(min_dwell_by_behavior or {})
        self.enabled_behaviors = dict(enabled_behaviors or {})
        self.pose_only_max_score = float(pose_only_max_score)

    @classmethod
    def from_thresholds_config(cls, thresholds_config: Optional[Dict[str, Any]]) -> "KinematicRuleBehaviorClassifier":
        """Builds a classifier instance parameterized from config/thresholds.yaml."""
        cfg = thresholds_config or {}
        behaviors = cfg.get("behaviors", {})
        fusion_cfg = cfg.get("object_concealment", {})
        pocket = behaviors.get("pocket_concealment", {})
        clothing = behaviors.get("under_clothing_concealment", {})
        backpack = behaviors.get("backpack_concealment", {})
        handbag = behaviors.get("handbag_concealment", {})

        min_dwell_by_behavior = {
            "pocket_score": int(pocket.get("min_dwell_frames", 4)),
            "clothing_score": int(clothing.get("min_dwell_frames", 4)),
            "backpack_score": int(backpack.get("min_dwell_frames", 4)),
            "handbag_score": int(handbag.get("min_dwell_frames", 4)),
        }
        enabled_behaviors = {
            "pocket_score": bool(pocket.get("enabled", True)),
            "clothing_score": bool(clothing.get("enabled", True)),
            "backpack_score": bool(backpack.get("enabled", True)),
            "handbag_score": bool(handbag.get("enabled", True)),
        }

        return cls(
            pocket_hip_proximity=float(pocket.get("proximity_hip_threshold", 0.20)),
            clothing_torso_proximity=float(clothing.get("proximity_torso_threshold", 0.22)),
            backpack_shoulder_proximity=float(backpack.get("proximity_shoulder_threshold", 0.28)),
            handbag_flank_proximity=float(handbag.get("proximity_flank_threshold", 0.25)),
            min_dwell_frames=min(min_dwell_by_behavior.values()),
            min_dwell_by_behavior=min_dwell_by_behavior,
            enabled_behaviors=enabled_behaviors,
            pose_only_max_score=float(fusion_cfg.get("pose_only_max_score", 0.55)),
        )

    def evaluate(
        self,
        track_id: int,
        pose_history: List[Dict[str, Any]],
        detected_bags: Optional[List[Dict[str, Any]]] = None,
        touch_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        scores = {
            "pocket_score": 0.0,
            "clothing_score": 0.0,
            "backpack_score": 0.0,
            "handbag_score": 0.0
        }

        has_bag_interaction = False
        if pose_history and len(pose_history) >= 2:
            pocket_dwell = 0
            clothing_dwell = 0
            backpack_dwell = 0
            handbag_dwell = 0

            total_frames = len(pose_history)

            for frame_pose in pose_history:
                if not frame_pose or not frame_pose.get("has_pose"):
                    continue

                lm = frame_pose.get("landmarks", {})
                lw = lm.get("left_wrist")
                rw = lm.get("right_wrist")
                ls = lm.get("left_shoulder")
                rs = lm.get("right_shoulder")
                lh = lm.get("left_hip")
                rh = lm.get("right_hip")

                # Need at least shoulders to establish upper body context
                if not (ls and rs):
                    continue

                # Scale-aware fallback estimation for partially occluded hips
                shoulder_span = math.hypot(rs["x"] - ls["x"], rs["y"] - ls["y"])
                est_torso = max(0.08, shoulder_span * 1.5)
                if not lh:
                    lh = {
                        "x": ls["x"],
                        "y": min(1.0, ls["y"] + est_torso),
                        "roi_x": ls.get("roi_x", ls["x"]),
                        "roi_y": ls.get("roi_y", ls["y"]) + est_torso,
                    }
                if not rh:
                    rh = {
                        "x": rs["x"],
                        "y": min(1.0, rs["y"] + est_torso),
                        "roi_x": rs.get("roi_x", rs["x"]),
                        "roi_y": rs.get("roi_y", rs["y"]) + est_torso,
                    }

                shoulder_mid = {
                    "x": (ls["x"] + rs["x"]) / 2.0,
                    "y": (ls["y"] + rs["y"]) / 2.0,
                }
                hip_mid = {
                    "x": (lh["x"] + rh["x"]) / 2.0,
                    "y": (lh["y"] + rh["y"]) / 2.0,
                }
                torso_height = max(0.08, euclidean_dist(shoulder_mid, hip_mid))
                scale_factor = REFERENCE_TORSO_HEIGHT / torso_height

                torso_mid = {
                    "x": (ls["x"] + rs["x"] + lh["x"] + rh["x"]) / 4.0,
                    "y": (ls["y"] + rs["y"] + lh["y"] + rh["y"]) / 4.0,
                    "roi_x": (ls.get("roi_x", ls["x"]) + rs.get("roi_x", rs["x"]) + lh.get("roi_x", lh["x"]) + rh.get("roi_x", rh["x"])) / 4.0,
                    "roi_y": (ls.get("roi_y", ls["y"]) + rs.get("roi_y", rs["y"]) + lh.get("roi_y", lh["y"]) + rh.get("roi_y", rh["y"])) / 4.0
                }

                # --- DIRECT OBJECT INTERACTION: Hand in Handbag / Backpack ---
                hand_in_bag = False
                hand_in_backpack = False
                if detected_bags:
                    for bag in detected_bags:
                        b_box = bag.get("box_xyxy", [0, 0, 0, 0])
                        b_type = bag.get("class_name", "handbag")
                        bx1, by1, bx2, by2 = b_box

                        margin_x = (bx2 - bx1) * 0.25
                        margin_y = (by2 - by1) * 0.25

                        for wrist in [lw, rw]:
                            if not wrist or "px" not in wrist or "py" not in wrist:
                                continue
                            wx = float(wrist["px"])
                            wy = float(wrist["py"])
                            if (bx1 - margin_x <= wx <= bx2 + margin_x) and (by1 - margin_y <= wy <= by2 + margin_y):
                                if b_type == "backpack":
                                    hand_in_backpack = True
                                else:
                                    hand_in_bag = True
                if hand_in_bag or hand_in_backpack:
                    has_bag_interaction = True

                # 1. Pocket Concealment Heuristic (torso-scale normalized):
                near_pocket = False
                hip_y_tol = 0.22 * torso_height
                if lw and (euclidean_dist(lw, lh) * scale_factor < self.pocket_hip_proximity) and (lw["y"] >= lh["y"] - hip_y_tol):
                    near_pocket = True
                if rw and (euclidean_dist(rw, rh) * scale_factor < self.pocket_hip_proximity) and (rw["y"] >= rh["y"] - hip_y_tol):
                    near_pocket = True
                if near_pocket:
                    pocket_dwell += 1

                # 2. Under-clothing Concealment Heuristic:
                near_clothing = False
                shoulder_y = min(ls["y"], rs["y"])
                hip_y = max(lh["y"], rh["y"])
                clothing_y_tol = 0.15 * torso_height
                if lw and shoulder_y <= lw["y"] <= (hip_y + clothing_y_tol):
                    if euclidean_dist(lw, torso_mid) * scale_factor < self.clothing_torso_proximity:
                        near_clothing = True
                if rw and shoulder_y <= rw["y"] <= (hip_y + clothing_y_tol):
                    if euclidean_dist(rw, torso_mid) * scale_factor < self.clothing_torso_proximity:
                        near_clothing = True
                if near_clothing:
                    clothing_dwell += 1

                # 3. Backpack Concealment Heuristic:
                near_backpack = False
                backpack_y_tol = 0.28 * torso_height
                if lw and (euclidean_dist(lw, ls) * scale_factor < self.backpack_shoulder_proximity) and (lw["y"] <= ls["y"] + backpack_y_tol):
                    near_backpack = True
                if rw and (euclidean_dist(rw, rs) * scale_factor < self.backpack_shoulder_proximity) and (rw["y"] <= rs["y"] + backpack_y_tol):
                    near_backpack = True
                if near_backpack or hand_in_backpack:
                    backpack_dwell += 1

                # 4. Handbag Concealment Heuristic:
                near_handbag = False
                if lw:
                    d_lh = euclidean_dist(lw, lh) * scale_factor
                    if self.pocket_hip_proximity * 0.6 < d_lh < self.handbag_flank_proximity:
                        near_handbag = True
                if rw:
                    d_rh = euclidean_dist(rw, rh) * scale_factor
                    if self.pocket_hip_proximity * 0.6 < d_rh < self.handbag_flank_proximity:
                        near_handbag = True
                if near_handbag or hand_in_bag:
                    handbag_dwell += 1

            # Response curve
            def dwell_to_score(dwell_count: int, total: int, score_key: str) -> float:
                if not self.enabled_behaviors.get(score_key, True):
                    return 0.0
                if dwell_count == 0:
                    return 0.0
                min_dwell = max(1, self.min_dwell_by_behavior.get(score_key, self.min_dwell_frames))
                ratio = dwell_count / float(total)
                if dwell_count < min_dwell:
                    return round(ratio * 0.5, 3)
                # Boost score when dwell sustained
                boosted = 0.60 + (ratio * 0.40)
                return round(min(1.0, max(0.0, boosted)), 3)

            scores["pocket_score"] = dwell_to_score(pocket_dwell, total_frames, "pocket_score")
            scores["clothing_score"] = dwell_to_score(clothing_dwell, total_frames, "clothing_score")
            scores["backpack_score"] = dwell_to_score(backpack_dwell, total_frames, "backpack_score")
            scores["handbag_score"] = dwell_to_score(handbag_dwell, total_frames, "handbag_score")

        # Object-guided concealment fusion when touch_context is supplied by the pipeline
        if touch_context is not None:
            boosts = touch_context.get("concealment_boosts", {})
            has_concealed = any(float(v) > 0.0 for v in boosts.values())
            has_object_interaction = bool(
                touch_context.get("has_active_touch")
                or touch_context.get("has_recent_touch")
                or has_bag_interaction
            )

            if has_concealed:
                for score_key in scores:
                    if self.enabled_behaviors.get(score_key, True):
                        scores[score_key] = round(
                            max(scores[score_key], float(boosts.get(score_key, 0.0))),
                            3,
                        )
            elif not has_object_interaction:
                # Single-person pose-only without any touched object or bag:
                # cap score to prevent false positives on normal posture/gestures.
                for score_key in scores:
                    scores[score_key] = round(min(scores[score_key], self.pose_only_max_score), 3)

        return scores

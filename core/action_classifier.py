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
        detected_bags: Optional[List[Dict[str, Any]]] = None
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
    Analyzes joint proximities, hand dwell time, elevation, and bag interaction across pose history.
    """

    def __init__(
        self,
        pocket_hip_proximity: float = 0.20,
        clothing_torso_proximity: float = 0.22,
        backpack_shoulder_proximity: float = 0.28,
        handbag_flank_proximity: float = 0.25,
        min_dwell_frames: int = 4
    ):
        self.pocket_hip_proximity = pocket_hip_proximity
        self.clothing_torso_proximity = clothing_torso_proximity
        self.backpack_shoulder_proximity = backpack_shoulder_proximity
        self.handbag_flank_proximity = handbag_flank_proximity
        self.min_dwell_frames = min_dwell_frames

    def evaluate(
        self,
        track_id: int,
        pose_history: List[Dict[str, Any]],
        detected_bags: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, float]:
        scores = {
            "pocket_score": 0.0,
            "clothing_score": 0.0,
            "backpack_score": 0.0,
            "handbag_score": 0.0
        }

        if not pose_history or len(pose_history) < 2:
            return scores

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

            # Fallback estimation for partially occluded hips
            if not lh:
                lh = {"x": ls["x"], "y": ls["y"] + 0.30, "roi_x": ls.get("roi_x", ls["x"]), "roi_y": ls.get("roi_y", ls["y"]) + 0.30}
            if not rh:
                rh = {"x": rs["x"], "y": rs["y"] + 0.30, "roi_x": rs.get("roi_x", rs["x"]), "roi_y": rs.get("roi_y", rs["y"]) + 0.30}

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
                        if not wrist:
                            continue
                        wx = wrist.get("px", wrist["x"])
                        wy = wrist.get("py", wrist["y"])
                        if (bx1 - margin_x <= wx <= bx2 + margin_x) and (by1 - margin_y <= wy <= by2 + margin_y):
                            if b_type == "backpack":
                                hand_in_backpack = True
                            else:
                                hand_in_bag = True

            # 1. Pocket Concealment Heuristic:
            near_pocket = False
            if lw and (euclidean_dist(lw, lh) < self.pocket_hip_proximity) and (lw["y"] >= lh["y"] - 0.08):
                near_pocket = True
            if rw and (euclidean_dist(rw, rh) < self.pocket_hip_proximity) and (rw["y"] >= rh["y"] - 0.08):
                near_pocket = True
            if near_pocket:
                pocket_dwell += 1

            # 2. Under-clothing Concealment Heuristic:
            near_clothing = False
            shoulder_y = min(ls["y"], rs["y"])
            hip_y = max(lh["y"], rh["y"])
            if lw and shoulder_y <= lw["y"] <= (hip_y + 0.05):
                if euclidean_dist(lw, torso_mid) < self.clothing_torso_proximity:
                    near_clothing = True
            if rw and shoulder_y <= rw["y"] <= (hip_y + 0.05):
                if euclidean_dist(rw, torso_mid) < self.clothing_torso_proximity:
                    near_clothing = True
            if near_clothing:
                clothing_dwell += 1

            # 3. Backpack Concealment Heuristic:
            near_backpack = False
            if lw and (euclidean_dist(lw, ls) < self.backpack_shoulder_proximity) and (lw["y"] <= ls["y"] + 0.10):
                near_backpack = True
            if rw and (euclidean_dist(rw, rs) < self.backpack_shoulder_proximity) and (rw["y"] <= rs["y"] + 0.10):
                near_backpack = True
            if near_backpack or hand_in_backpack:
                backpack_dwell += 1

            # 4. Handbag Concealment Heuristic:
            near_handbag = False
            if lw:
                d_lh = euclidean_dist(lw, lh)
                if self.pocket_hip_proximity * 0.6 < d_lh < self.handbag_flank_proximity:
                    near_handbag = True
            if rw:
                d_rh = euclidean_dist(rw, rh)
                if self.pocket_hip_proximity * 0.6 < d_rh < self.handbag_flank_proximity:
                    near_handbag = True
            if near_handbag or hand_in_bag:
                handbag_dwell += 1

        # Response curve
        def dwell_to_score(dwell_count: int, total: int) -> float:
            if dwell_count == 0:
                return 0.0
            ratio = dwell_count / float(total)
            if dwell_count < self.min_dwell_frames:
                return round(ratio * 0.5, 3)
            # Boost score when dwell sustained
            boosted = 0.60 + (ratio * 0.40)
            return round(min(1.0, max(0.0, boosted)), 3)

        scores["pocket_score"] = dwell_to_score(pocket_dwell, total_frames)
        scores["clothing_score"] = dwell_to_score(clothing_dwell, total_frames)
        scores["backpack_score"] = dwell_to_score(backpack_dwell, total_frames)
        scores["handbag_score"] = dwell_to_score(handbag_dwell, total_frames)

        return scores

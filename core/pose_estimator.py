"""Stage 4: MediaPipe Body & Hand Pose Analysis with Skeleton Tracking."""
import cv2
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from collections import deque
import mediapipe as mp

logger = logging.getLogger("VisShopAI.PoseEstimator")

# Standard skeleton limb connections for visualization
SKELETON_CONNECTIONS = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("right_hip", "right_knee")
]

class PersonPoseHistory:
    """Stores temporal sequence of body/hand landmarks for a specific person track ID."""

    def __init__(self, track_id: int, maxlen: int = 30):
        self.track_id = track_id
        self.maxlen = maxlen
        self.history: deque = deque(maxlen=maxlen)

    def append(self, pose_data: Dict[str, Any]):
        self.history.append(pose_data)

    def get_recent(self, count: int = 15) -> List[Dict[str, Any]]:
        return list(self.history)[-count:]


class PoseEstimator:
    """MediaPipe Pose estimator supporting full-frame and ROI tracking with skeleton extraction."""

    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.3,
        min_tracking_confidence: float = 0.3,
        adaptive_frame_skipping: bool = False,
        frame_interval_cpu: int = 1,
        frame_interval_gpu: int = 1,
        is_gpu: bool = False
    ):
        self.adaptive_frame_skipping = adaptive_frame_skipping
        self.frame_interval = frame_interval_gpu if is_gpu else frame_interval_cpu
        self._frame_index: int = 0

        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            enable_segmentation=False
        )

        self.pose_histories: Dict[int, PersonPoseHistory] = {}
        self.last_full_landmarks = None

    def process_person(
        self,
        frame: np.ndarray,
        track_id: int,
        box_xyxy: List[float],
        force_process: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        Processes person pose, supporting both person ROI and full-frame context.
        Returns structured landmarks dictionary mapped to global frame coordinates.
        """
        self._frame_index += 1
        fh, fw = frame.shape[:2]

        # Check adaptive frame skipping
        if self.adaptive_frame_skipping and not force_process:
            if self._frame_index % self.frame_interval != 0:
                history = self.pose_histories.get(track_id)
                if history and len(history.history) > 0:
                    return history.history[-1]

        # Process on full-frame RGB for robust detection across occlusions
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)

        pose_data = {
            "track_id": track_id,
            "has_pose": False,
            "has_left_hand": False,
            "has_right_hand": False,
            "landmarks": {}
        }

        if results and results.pose_landmarks:
            pose_data["has_pose"] = True
            lm = results.pose_landmarks.landmark

            keypoint_indices = {
                "nose": 0,
                "left_shoulder": 11,
                "right_shoulder": 12,
                "left_elbow": 13,
                "right_elbow": 14,
                "left_wrist": 15,
                "right_wrist": 16,
                "left_pinky": 17,
                "right_pinky": 18,
                "left_index": 19,
                "right_index": 20,
                "left_thumb": 21,
                "right_thumb": 22,
                "left_hip": 23,
                "right_hip": 24,
                "left_knee": 25,
                "right_knee": 26
            }

            for name, idx in keypoint_indices.items():
                if idx < len(lm):
                    point = lm[idx]
                    vis = float(getattr(point, "visibility", 1.0))
                    # Landmark (x, y) from MediaPipe are already normalized to full frame [0.0, 1.0]
                    pose_data["landmarks"][name] = {
                        "x": float(point.x),
                        "y": float(point.y),
                        "px": int(point.x * fw),
                        "py": int(point.y * fh),
                        "roi_x": float(point.x),
                        "roi_y": float(point.y),
                        "visibility": vis
                    }

            # Mark left/right hand availability when wrist or finger tips are visible
            for side, flag_key in [("left", "has_left_hand"), ("right", "has_right_hand")]:
                hand_keys = [f"{side}_wrist", f"{side}_index", f"{side}_thumb", f"{side}_pinky"]
                pose_data[flag_key] = any(
                    pose_data["landmarks"].get(k, {}).get("visibility", 0.0) >= 0.25
                    for k in hand_keys
                )

            # Graceful occlusion fallback: if hips are missing or low visibility, estimate from shoulders/elbows
            ls = pose_data["landmarks"].get("left_shoulder")
            rs = pose_data["landmarks"].get("right_shoulder")
            lh = pose_data["landmarks"].get("left_hip")
            rh = pose_data["landmarks"].get("right_hip")

            if ls and rs and (not lh or lh["visibility"] < 0.4):
                torso_len = 0.28
                pose_data["landmarks"]["left_hip"] = {
                    "x": ls["x"],
                    "y": min(1.0, ls["y"] + torso_len),
                    "px": int(ls["x"] * fw),
                    "py": int(min(1.0, ls["y"] + torso_len) * fh),
                    "roi_x": ls["x"],
                    "roi_y": min(1.0, ls["y"] + torso_len),
                    "visibility": 0.5
                }
            if rs and ls and (not rh or rh["visibility"] < 0.4):
                torso_len = 0.28
                pose_data["landmarks"]["right_hip"] = {
                    "x": rs["x"],
                    "y": min(1.0, rs["y"] + torso_len),
                    "px": int(rs["x"] * fw),
                    "py": int(min(1.0, rs["y"] + torso_len) * fh),
                    "roi_x": rs["x"],
                    "roi_y": min(1.0, rs["y"] + torso_len),
                    "visibility": 0.5
                }

        # Update person pose history
        if track_id not in self.pose_histories:
            self.pose_histories[track_id] = PersonPoseHistory(track_id)
        self.pose_histories[track_id].append(pose_data)

        return pose_data

    def get_history(self, track_id: int) -> Optional[PersonPoseHistory]:
        return self.pose_histories.get(track_id)

    def close(self):
        """Releases MediaPipe resources."""
        if hasattr(self, "pose") and self.pose is not None:
            self.pose.close()

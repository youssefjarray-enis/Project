"""Stage 4: MediaPipe Body & Hand Pose Analysis with Skeleton Tracking."""
import math
import cv2
import logging
import numpy as np
from typing import List, Dict, Any, Optional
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

KEYPOINT_INDICES = {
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
    "right_knee": 26,
}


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
    """MediaPipe Pose estimator supporting per-person ROI cropping and global coordinate mapping."""

    def __init__(
        self,
        static_image_mode: bool = True,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.3,
        min_tracking_confidence: float = 0.3,
        adaptive_frame_skipping: bool = False,
        frame_interval_cpu: int = 1,
        frame_interval_gpu: int = 1,
        is_gpu: bool = False,
        use_roi_crop: bool = True,
        roi_padding: float = 0.15,
        history_length: int = 30,
    ):
        self.adaptive_frame_skipping = adaptive_frame_skipping
        self.frame_interval = max(1, int(frame_interval_gpu if is_gpu else frame_interval_cpu))
        self.use_roi_crop = use_roi_crop
        self.roi_padding = max(0.0, float(roi_padding))
        self.history_length = max(2, int(history_length))

        # Per-person ROI crops require stateless inference so tracks do not pollute each other's temporal state.
        effective_static_mode = True if self.use_roi_crop else bool(static_image_mode)

        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=effective_static_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            enable_segmentation=False
        )

        self.pose_histories: Dict[int, PersonPoseHistory] = {}
        self._track_frame_counts: Dict[int, int] = {}

    def _compute_crop_bounds(
        self,
        box_xyxy: Optional[List[float]],
        frame_w: int,
        frame_h: int
    ) -> Optional[tuple]:
        """Returns padded integer crop bounds (cx1, cy1, cx2, cy2) or None for full-frame."""
        if not self.use_roi_crop or not box_xyxy or len(box_xyxy) != 4:
            return (0, 0, frame_w, frame_h)

        x1, y1, x2, y2 = [float(v) for v in box_xyxy]
        bw = x2 - x1
        bh = y2 - y1
        if bw < 8.0 or bh < 8.0:
            return None

        pad_x = bw * self.roi_padding
        pad_y = bh * self.roi_padding
        cx1 = max(0, int(math.floor(x1 - pad_x)))
        cy1 = max(0, int(math.floor(y1 - pad_y)))
        cx2 = min(frame_w, int(math.ceil(x2 + pad_x)))
        cy2 = min(frame_h, int(math.ceil(y2 + pad_y)))

        if (cx2 - cx1) < 8 or (cy2 - cy1) < 8:
            return None
        return (cx1, cy1, cx2, cy2)

    def process_person(
        self,
        frame: np.ndarray,
        track_id: int,
        box_xyxy: Optional[List[float]],
        force_process: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        Processes pose for a single tracked person using a padded ROI crop when available.
        Returns structured landmarks dictionary mapped to global frame coordinates.
        """
        fh, fw = frame.shape[:2]
        track_step = self._track_frame_counts.get(track_id, 0)
        self._track_frame_counts[track_id] = track_step + 1

        # Per-track adaptive frame skipping
        if self.adaptive_frame_skipping and not force_process and self.frame_interval > 1:
            if track_step % self.frame_interval != 0:
                history = self.pose_histories.get(track_id)
                if history and len(history.history) > 0:
                    return history.history[-1]

        pose_data = {
            "track_id": track_id,
            "has_pose": False,
            "has_left_hand": False,
            "has_right_hand": False,
            "landmarks": {}
        }

        crop_bounds = self._compute_crop_bounds(box_xyxy, fw, fh)
        if crop_bounds is None:
            if track_id not in self.pose_histories:
                self.pose_histories[track_id] = PersonPoseHistory(track_id, maxlen=self.history_length)
            self.pose_histories[track_id].append(pose_data)
            return pose_data

        cx1, cy1, cx2, cy2 = crop_bounds
        crop_w = float(cx2 - cx1)
        crop_h = float(cy2 - cy1)
        roi_bgr = frame[cy1:cy2, cx1:cx2]
        if roi_bgr.size == 0:
            if track_id not in self.pose_histories:
                self.pose_histories[track_id] = PersonPoseHistory(track_id, maxlen=self.history_length)
            self.pose_histories[track_id].append(pose_data)
            return pose_data

        rgb_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_roi)

        if results and results.pose_landmarks:
            pose_data["has_pose"] = True
            lm = results.pose_landmarks.landmark

            for name, idx in KEYPOINT_INDICES.items():
                if idx < len(lm):
                    point = lm[idx]
                    vis = float(getattr(point, "visibility", 1.0))
                    roi_x = float(point.x)
                    roi_y = float(point.y)
                    px_f = cx1 + roi_x * crop_w
                    py_f = cy1 + roi_y * crop_h
                    gx = max(0.0, min(1.0, px_f / float(fw)))
                    gy = max(0.0, min(1.0, py_f / float(fh)))
                    pose_data["landmarks"][name] = {
                        "x": gx,
                        "y": gy,
                        "px": int(round(max(0.0, min(float(fw - 1), px_f)))),
                        "py": int(round(max(0.0, min(float(fh - 1), py_f)))),
                        "roi_x": roi_x,
                        "roi_y": roi_y,
                        "visibility": vis
                    }

            # Mark left/right hand availability when wrist or finger tips are visible
            for side, flag_key in [("left", "has_left_hand"), ("right", "has_right_hand")]:
                hand_keys = [f"{side}_wrist", f"{side}_index", f"{side}_thumb", f"{side}_pinky"]
                pose_data[flag_key] = any(
                    pose_data["landmarks"].get(k, {}).get("visibility", 0.0) >= 0.25
                    for k in hand_keys
                )

            # Proportional occlusion fallback when hips are missing or low visibility
            ls = pose_data["landmarks"].get("left_shoulder")
            rs = pose_data["landmarks"].get("right_shoulder")
            lh = pose_data["landmarks"].get("left_hip")
            rh = pose_data["landmarks"].get("right_hip")

            if ls and rs:
                shoulder_span = math.hypot(rs["x"] - ls["x"], rs["y"] - ls["y"])
                est_torso = max(0.08, min(0.45, max(shoulder_span * 1.5, 0.35 * (crop_h / float(fh)))))
                for side_name, shoulder, hip in (("left_hip", ls, lh), ("right_hip", rs, rh)):
                    if not hip or hip["visibility"] < 0.4:
                        est_y = min(1.0, shoulder["y"] + est_torso)
                        est_roi_y = min(1.0, shoulder["roi_y"] + (est_y - shoulder["y"]) * (float(fh) / crop_h))
                        pose_data["landmarks"][side_name] = {
                            "x": shoulder["x"],
                            "y": est_y,
                            "px": shoulder["px"],
                            "py": int(round(min(float(fh - 1), est_y * fh))),
                            "roi_x": shoulder["roi_x"],
                            "roi_y": est_roi_y,
                            "visibility": 0.5
                        }

        # Update person pose history
        if track_id not in self.pose_histories:
            self.pose_histories[track_id] = PersonPoseHistory(track_id, maxlen=self.history_length)
        self.pose_histories[track_id].append(pose_data)

        return pose_data

    def cleanup_old_tracks(self, active_track_ids: List[int]):
        """Prunes pose history and frame counters for tracks no longer active."""
        active = set(active_track_ids)
        for tid in [k for k in self.pose_histories if k not in active]:
            del self.pose_histories[tid]
        for tid in [k for k in self._track_frame_counts if k not in active]:
            del self._track_frame_counts[tid]

    def get_history(self, track_id: int) -> Optional[PersonPoseHistory]:
        return self.pose_histories.get(track_id)

    def close(self):
        """Releases MediaPipe resources."""
        if hasattr(self, "pose") and self.pose is not None:
            self.pose.close()

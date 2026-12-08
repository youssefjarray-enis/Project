"""Stage 3: DeepSORT Multi-Person Tracker with Trajectory & History Management."""
import logging
import os
import sys
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from collections import deque

# Ensure pkg_resources is available for deep_sort_realtime
try:
    import pkg_resources
except ImportError:
    try:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "setuptools"])
        import pkg_resources
    except Exception:
        import types
        import importlib.util
        dummy_pkg = types.ModuleType("pkg_resources")
        def _resource_filename(pkg_name, resource_path):
            spec = importlib.util.find_spec(pkg_name)
            if spec and spec.origin:
                pkg_dir = os.path.dirname(spec.origin)
                return os.path.join(pkg_dir, resource_path)
            return resource_path
        dummy_pkg.resource_filename = _resource_filename
        sys.modules["pkg_resources"] = dummy_pkg

from deep_sort_realtime.deepsort_tracker import DeepSort

logger = logging.getLogger("VisShopAI.DeepSORTTracker")

class PersonTrack:
    """Maintains state, trajectory, and temporal history for an individual track ID."""

    def __init__(self, track_id: int, initial_bbox: List[float], max_history: int = 60):
        self.track_id = track_id
        self.max_history = max_history
        self.trajectory: deque = deque(maxlen=max_history)  # Center points (cx, cy)
        self.bbox_history: deque = deque(maxlen=max_history)  # [x1, y1, x2, y2]
        self.last_seen_frame: int = 0
        self.missed_frames: int = 0
        self.is_confirmed: bool = False

        self.update_bbox(initial_bbox)

    def update_bbox(self, bbox: List[float]):
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        self.trajectory.append((cx, cy))
        self.bbox_history.append(bbox)
        self.missed_frames = 0

    @property
    def current_bbox(self) -> List[float]:
        return self.bbox_history[-1] if self.bbox_history else [0, 0, 0, 0]

    @property
    def current_center(self) -> Tuple[float, float]:
        return self.trajectory[-1] if self.trajectory else (0.0, 0.0)


class MultiPersonTracker:
    """Wraps deep-sort-realtime to manage continuous person tracking."""

    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 3,
        nn_budget: int = 100,
        max_cosine_distance: float = 0.3,
        embedder: str = "mobilenet"
    ):
        self.max_age = max_age
        self.n_init = n_init
        self.nn_budget = nn_budget
        self.max_cosine_distance = max_cosine_distance

        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nn_budget=nn_budget,
            max_cosine_distance=max_cosine_distance,
            embedder=embedder,
            half=False,
            bgr=True
        )

        self.tracks: Dict[int, PersonTrack] = {}

    def update(
        self,
        formatted_detections: List[Tuple[List[float], float, str]],
        frame: np.ndarray
    ) -> List[Dict[str, Any]]:
        """
        Updates DeepSORT tracks with new frame detections.
        Returns active confirmed tracks:
        [
            {
                "track_id": int,
                "box_xyxy": [x1, y1, x2, y2],
                "confidence": float,
                "is_confirmed": bool
            }, ...
        ]
        """
        raw_tracks = self.tracker.update_tracks(formatted_detections, frame=frame)
        active_results = []
        current_active_ids = set()

        for track in raw_tracks:
            if not track.is_confirmed():
                continue

            track_id = int(track.track_id)
            current_active_ids.add(track_id)

            # DeepSort to_ltrb returns [left, top, right, bottom]
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = [float(v) for v in ltrb]

            # Clip coordinates to frame boundaries
            h, w = frame.shape[:2]
            x1 = max(0.0, min(float(w - 1), x1))
            y1 = max(0.0, min(float(h - 1), y1))
            x2 = max(0.0, min(float(w - 1), x2))
            y2 = max(0.0, min(float(h - 1), y2))

            bbox = [x1, y1, x2, y2]

            # Update or create person track history
            if track_id not in self.tracks:
                self.tracks[track_id] = PersonTrack(track_id, bbox)
            else:
                self.tracks[track_id].update_bbox(bbox)

            self.tracks[track_id].is_confirmed = True

            active_results.append({
                "track_id": track_id,
                "box_xyxy": bbox,
                "confidence": float(track.get_det_conf() or 0.85),
                "is_confirmed": True
            })

        # Housekeeping: prune old tracks missing beyond max_age
        stale_ids = [
            tid for tid, ptrack in self.tracks.items()
            if tid not in current_active_ids and ptrack.missed_frames > self.max_age
        ]
        for tid in stale_ids:
            del self.tracks[tid]

        # Increment missed frames for inactive tracks
        for tid, ptrack in self.tracks.items():
            if tid not in current_active_ids:
                ptrack.missed_frames += 1

        return active_results

    def get_track_history(self, track_id: int) -> Optional[PersonTrack]:
        return self.tracks.get(track_id)

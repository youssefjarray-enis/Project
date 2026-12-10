"""Stage 6: Alert Manager for Incident Lifecycle, Snapshots & Database Persistence."""
import os
import cv2
import uuid
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np

from database.database import DatabaseManager
from database.models import EventModel, SnapshotModel

logger = logging.getLogger("VisShopAI.AlertManager")

class AlertManager:
    """Manages potential incident alerts, snapshots, and persistent audit logging."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        thresholds_config: Dict[str, Any],
        snapshot_dir: str = "storage/snapshots",
        sticky_suspicious: Optional[bool] = None,
    ):
        self.db = db_manager
        self.thresholds = thresholds_config.get("behaviors", {})
        if sticky_suspicious is None:
            sticky_suspicious = bool(
                thresholds_config.get("object_concealment", {}).get("sticky_suspicious", True)
            )
        self.sticky_suspicious = bool(sticky_suspicious)
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        # Active in-memory alerts for real-time visual feedback
        self.active_alerts: Dict[int, Dict[str, Any]] = {}

    def update_thresholds(self, new_thresholds: Dict[str, Any]):
        """Allows dynamic runtime updates to behavioral thresholds."""
        self.thresholds = new_thresholds

    def process_verdicts(
        self,
        camera_id: str,
        track_id: int,
        bbox_xyxy: List[float],
        filter_verdicts: Dict[str, Dict[str, Any]],
        current_frame: np.ndarray,
        timestamp: Optional[float] = None,
        concealed_objects: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Evaluates filter verdicts against configured thresholds, saves snapshots,
        and logs incidents to database.
        """
        generated_events = []
        now_ts = time.time() if timestamp is None else timestamp
        now_str = datetime.fromtimestamp(now_ts).strftime("%Y-%m-%d %H:%M:%S")
        concealed_names = sorted({
            str(c.get("object_class", "")).upper()
            for c in (concealed_objects or [])
            if c.get("object_class")
        })

        for b_key, b_info in self.thresholds.items():
            if not b_info.get("enabled", True):
                continue

            verdict = filter_verdicts.get(b_key, {})
            smoothed_score = verdict.get("smoothed_score", 0.0)
            threshold = float(b_info.get("threshold", 0.65))

            # If behavior hysteresis is actively engaged and score meets threshold, maintain visual alert
            is_active = verdict.get("is_active_hysteresis", False)
            if is_active and smoothed_score >= threshold:
                prev = self.active_alerts.get(track_id, {})
                existing_concealed = prev.get("concealed_objects", [])
                merged_concealed = sorted(set(existing_concealed) | set(concealed_names))
                self.active_alerts[track_id] = {
                    "event_id": prev.get("event_id", f"EVT-{int(now_ts)}"),
                    "behavior_category": b_key,
                    "behavior_name": b_info.get("name", b_key),
                    "confidence": max(float(prev.get("confidence", 0.0)), smoothed_score),
                    "concealed_objects": merged_concealed,
                    "is_sticky": self.sticky_suspicious or bool(prev.get("is_sticky", False)),
                    "expiry_time": now_ts + 1.2
                }

            # If passed cooldown, trigger full incident event log & snapshot
            if verdict.get("trigger_alert", False) and smoothed_score >= threshold:
                event_id = f"EVT-{int(now_ts)}-{uuid.uuid4().hex[:6].upper()}"
                obj_suffix = f" [{', '.join(concealed_names)}]" if concealed_names else ""

                # Save snapshot image
                snapshot_filename = f"{event_id}.jpg"
                snapshot_path = str(self.snapshot_dir / snapshot_filename)
                try:
                    snap_copy = current_frame.copy()
                    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
                    cv2.rectangle(snap_copy, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        snap_copy,
                        f"POTENTIAL: {b_info.get('name', b_key)}{obj_suffix} ({smoothed_score:.2f})",
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )
                    cv2.imwrite(snapshot_path, snap_copy)
                except Exception as e:
                    logger.error(f"Failed to save snapshot {snapshot_path}: {e}")
                    snapshot_path = ""

                notes = "Potential concealment behavior flagged for operator review."
                if concealed_names:
                    notes = f"Touched object concealed ({', '.join(concealed_names)}) — flagged for operator review."

                x1, y1, x2, y2 = bbox_xyxy
                event = EventModel(
                    id=event_id,
                    timestamp=now_str,
                    camera_id=camera_id,
                    tracking_id=track_id,
                    behavior_category=b_key,
                    confidence_score=round(smoothed_score, 3),
                    bbox_x1=round(x1, 1),
                    bbox_y1=round(y1, 1),
                    bbox_x2=round(x2, 1),
                    bbox_y2=round(y2, 1),
                    snapshot_path=snapshot_path,
                    status="pending_review",
                    reviewer_notes=notes
                )

                self.db.log_event(event)
                logger.info(f"Potential incident alert generated: {event_id} (Track: {track_id}, {b_key}{obj_suffix}: {smoothed_score})")

                prev = self.active_alerts.get(track_id, {})
                merged_concealed = sorted(set(prev.get("concealed_objects", [])) | set(concealed_names))
                self.active_alerts[track_id] = {
                    "event_id": event_id,
                    "behavior_category": b_key,
                    "behavior_name": b_info.get("name", b_key),
                    "confidence": max(float(prev.get("confidence", 0.0)), smoothed_score),
                    "concealed_objects": merged_concealed,
                    "is_sticky": self.sticky_suspicious,
                    "expiry_time": now_ts + 2.0
                }

                generated_events.append(event.to_dict())

        # Cleanup expired non-sticky active alerts
        expired = [
            tid for tid, alert in self.active_alerts.items()
            if not alert.get("is_sticky", False) and alert["expiry_time"] < now_ts
        ]
        for tid in expired:
            del self.active_alerts[tid]

        return generated_events

    def cleanup_old_tracks(self, active_track_ids: List[int]):
        """Removes sticky/active alerts only once a tracked person leaves the scene."""
        active = set(active_track_ids)
        for tid in [t for t in self.active_alerts if t not in active]:
            del self.active_alerts[tid]

    def get_active_alert_for_track(self, track_id: int) -> Optional[Dict[str, Any]]:
        return self.active_alerts.get(track_id)

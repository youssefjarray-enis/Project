"""Database Manager for VisShop AI."""
import sqlite3
import json
import os
import threading
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from database.models import CameraModel, EventModel, SnapshotModel

class DatabaseManager:
    """Thread-safe SQLite database manager for VisShop AI."""

    def __init__(self, db_path: str = "storage/visshop.db", schema_path: str = "database/schema.sql"):
        self.db_path = db_path
        self.schema_path = schema_path
        self._lock = threading.Lock()
        
        # Ensure parent directory exists
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_db(self):
        """Initialize SQLite database tables from schema."""
        with self._lock:
            with self._get_connection() as conn:
                if os.path.exists(self.schema_path):
                    with open(self.schema_path, "r", encoding="utf-8") as f:
                        conn.executescript(f.read())
                conn.commit()

    # --- Camera Operations ---
    def insert_or_update_camera(self, camera: CameraModel) -> bool:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                now = datetime.now().isoformat()
                cursor.execute("""
                    INSERT INTO cameras (id, name, type, source, resolution_w, resolution_h, target_fps, enabled, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        name=excluded.name,
                        type=excluded.type,
                        source=excluded.source,
                        resolution_w=excluded.resolution_w,
                        resolution_h=excluded.resolution_h,
                        target_fps=excluded.target_fps,
                        enabled=excluded.enabled,
                        updated_at=?
                """, (
                    camera.id, camera.name, camera.type, camera.source,
                    camera.resolution_w, camera.resolution_h, camera.target_fps,
                    1 if camera.enabled else 0, now, now, now
                ))
                conn.commit()
                return True

    def get_cameras(self, enabled_only: bool = False) -> List[CameraModel]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                query = "SELECT * FROM cameras"
                if enabled_only:
                    query += " WHERE enabled = 1"
                rows = cursor.execute(query).fetchall()
                return [
                    CameraModel(
                        id=row["id"],
                        name=row["name"],
                        type=row["type"],
                        source=row["source"],
                        resolution_w=row["resolution_w"],
                        resolution_h=row["resolution_h"],
                        target_fps=row["target_fps"],
                        enabled=bool(row["enabled"]),
                        created_at=row["created_at"],
                        updated_at=row["updated_at"]
                    )
                    for row in rows
                ]

    def delete_camera(self, camera_id: str) -> bool:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM cameras WHERE id = ?", (camera_id,))
                conn.commit()
                return cursor.rowcount > 0

    # --- Event Operations ---
    def log_event(self, event: EventModel) -> bool:
        """Record a potential incident event and save status history."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                now = datetime.now().isoformat()
                # Ensure camera entry exists to prevent FK constraint failure
                cursor.execute("""
                    INSERT OR IGNORE INTO cameras (id, name, type, source)
                    VALUES (?, ?, 'auto_discovered', ?)
                """, (event.camera_id, f"Camera {event.camera_id}", event.camera_id))

                cursor.execute("""
                    INSERT INTO events (
                        id, timestamp, camera_id, tracking_id, behavior_category,
                        confidence_score, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        snapshot_path, status, reviewer_notes, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    event.id, event.timestamp, event.camera_id, event.tracking_id,
                    event.behavior_category, event.confidence_score,
                    event.bbox_x1, event.bbox_y1, event.bbox_x2, event.bbox_y2,
                    event.snapshot_path, event.status, event.reviewer_notes, now, now
                ))

                # Log initial status change
                cursor.execute("""
                    INSERT INTO alert_status_history (event_id, old_status, new_status, changed_by, notes, changed_at)
                    VALUES (?, NULL, ?, 'system_detection', 'Initial potential concealment alert generated', ?)
                """, (event.id, event.status, now))

                conn.commit()
                return True

    def update_event_status(self, event_id: str, new_status: str, notes: Optional[str] = None, changed_by: str = "security_operator") -> bool:
        """Update event review status and append to audit history."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                # Get current status
                curr = cursor.execute("SELECT status FROM events WHERE id = ?", (event_id,)).fetchone()
                if not curr:
                    return False
                old_status = curr["status"]
                now = datetime.now().isoformat()

                cursor.execute("""
                    UPDATE events
                    SET status = ?, reviewer_notes = COALESCE(?, reviewer_notes), updated_at = ?
                    WHERE id = ?
                """, (new_status, notes, now, event_id))

                cursor.execute("""
                    INSERT INTO alert_status_history (event_id, old_status, new_status, changed_by, notes, changed_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (event_id, old_status, new_status, changed_by, notes, now))

                conn.commit()
                return True

    def get_events(
        self,
        camera_id: Optional[str] = None,
        behavior_category: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                query = "SELECT * FROM events WHERE 1=1"
                params = []

                if camera_id:
                    query += " AND camera_id = ?"
                    params.append(camera_id)
                if behavior_category:
                    query += " AND behavior_category = ?"
                    params.append(behavior_category)
                if status:
                    query += " AND status = ?"
                    params.append(status)

                query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
                params.extend([limit, offset])

                rows = cursor.execute(query, params).fetchall()
                return [dict(row) for row in rows]

    def get_event_statistics(self) -> Dict[str, Any]:
        """Aggregate high-level system metrics."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                total_events = cursor.execute("SELECT COUNT(*) FROM events").fetchone()[0]
                pending_alerts = cursor.execute("SELECT COUNT(*) FROM events WHERE status = 'pending_review'").fetchone()[0]
                verified_events = cursor.execute("SELECT COUNT(*) FROM events WHERE status = 'verified_suspicious'").fetchone()[0]
                false_alarms = cursor.execute("SELECT COUNT(*) FROM events WHERE status = 'false_alarm'").fetchone()[0]

                # Events today
                today_prefix = datetime.now().strftime("%Y-%m-%d")
                events_today = cursor.execute(
                    "SELECT COUNT(*) FROM events WHERE timestamp LIKE ?", (f"{today_prefix}%",)
                ).fetchone()[0]

                # Group by behavior
                by_behavior = cursor.execute("""
                    SELECT behavior_category, COUNT(*) as cnt
                    FROM events
                    GROUP BY behavior_category
                """).fetchall()

                # Group by camera
                by_camera = cursor.execute("""
                    SELECT camera_id, COUNT(*) as cnt
                    FROM events
                    GROUP BY camera_id
                """).fetchall()

                return {
                    "total_events": total_events,
                    "pending_alerts": pending_alerts,
                    "verified_events": verified_events,
                    "false_alarms": false_alarms,
                    "events_today": events_today,
                    "by_behavior": {row["behavior_category"]: row["cnt"] for row in by_behavior},
                    "by_camera": {row["camera_id"]: row["cnt"] for row in by_camera}
                }

    def cleanup_old_data(self, retention_days: int = 30) -> int:
        """Purge events older than retention_days, adhering to data retention policies."""
        with self._lock:
            cutoff = (datetime.now() - timedelta(days=retention_days)).isoformat()
            with self._get_connection() as conn:
                cursor = conn.cursor()
                # Find old snapshots to remove files
                old_snapshots = cursor.execute(
                    "SELECT file_path FROM event_snapshots WHERE captured_at < ?", (cutoff,)
                ).fetchall()
                for snap in old_snapshots:
                    try:
                        if os.path.exists(snap["file_path"]):
                            os.remove(snap["file_path"])
                    except Exception:
                        pass

                cursor.execute("DELETE FROM events WHERE timestamp < ?", (cutoff,))
                deleted = cursor.rowcount
                conn.commit()
                return deleted

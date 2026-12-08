"""Unit tests for VisShop AI Database Operations."""
import os
import tempfile
import pytest
from database.database import DatabaseManager
from database.models import CameraModel, EventModel

@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db = DatabaseManager(db_path=path, schema_path="database/schema.sql")
    yield db
    if os.path.exists(path):
        try:
            os.remove(path)
        except Exception:
            pass

def test_camera_crud(temp_db):
    cam = CameraModel(
        id="test_cam_1",
        name="Entrance Test",
        type="usb",
        source="0",
        resolution_w=1280,
        resolution_h=720,
        target_fps=30,
        enabled=True
    )
    # Insert
    assert temp_db.insert_or_update_camera(cam) is True

    # Read
    cams = temp_db.get_cameras()
    assert len(cams) == 1
    assert cams[0].id == "test_cam_1"
    assert cams[0].name == "Entrance Test"

    # Delete
    assert temp_db.delete_camera("test_cam_1") is True
    assert len(temp_db.get_cameras()) == 0

def test_event_logging_and_status(temp_db):
    event = EventModel(
        id="EVT-TEST-001",
        timestamp="2026-11-03 10:00:00",
        camera_id="test_cam_1",
        tracking_id=5,
        behavior_category="pocket_concealment",
        confidence_score=0.82,
        bbox_x1=100.0,
        bbox_y1=150.0,
        bbox_x2=200.0,
        bbox_y2=350.0,
        snapshot_path="storage/snapshots/test.jpg",
        status="pending_review",
        reviewer_notes="Test note"
    )

    # Log event
    assert temp_db.log_event(event) is True

    # Retrieve event
    events = temp_db.get_events(camera_id="test_cam_1")
    assert len(events) == 1
    assert events[0]["id"] == "EVT-TEST-001"
    assert events[0]["status"] == "pending_review"

    # Update review status
    assert temp_db.update_event_status("EVT-TEST-001", "verified_suspicious", notes="Verified by operator") is True
    updated = temp_db.get_events(status="verified_suspicious")
    assert len(updated) == 1
    assert updated[0]["status"] == "verified_suspicious"
    assert updated[0]["reviewer_notes"] == "Verified by operator"

def test_event_statistics(temp_db):
    for i in range(3):
        e = EventModel(
            id=f"EVT-00{i}",
            timestamp="2026-11-03 10:00:00",
            camera_id="cam_main",
            tracking_id=i,
            behavior_category="pocket_concealment" if i < 2 else "backpack_concealment",
            confidence_score=0.75 + (i * 0.05),
            bbox_x1=0, bbox_y1=0, bbox_x2=10, bbox_y2=10
        )
        temp_db.log_event(e)

    stats = temp_db.get_event_statistics()
    assert stats["total_events"] == 3
    assert stats["pending_alerts"] == 3
    assert stats["by_behavior"]["pocket_concealment"] == 2
    assert stats["by_behavior"]["backpack_concealment"] == 1

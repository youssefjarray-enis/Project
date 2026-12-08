"""Data models for VisShop AI."""
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional, Tuple, Dict, Any

@dataclass
class CameraModel:
    id: str
    name: str
    type: str  # 'usb', 'file', 'rtsp', 'ip'
    source: str
    resolution_w: int = 1280
    resolution_h: int = 720
    target_fps: int = 25
    enabled: bool = True
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class EventModel:
    id: str
    timestamp: str
    camera_id: str
    tracking_id: int
    behavior_category: str
    confidence_score: float
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    snapshot_path: Optional[str] = None
    status: str = "pending_review"  # 'pending_review', 'acknowledged', 'verified_suspicious', 'false_alarm', 'resolved'
    reviewer_notes: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2)

@dataclass
class SnapshotModel:
    id: str
    event_id: str
    file_path: str
    file_size_bytes: int = 0
    mime_type: str = "image/jpeg"
    captured_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

"""Unit tests for YOLO Person Detector."""
import pytest
import numpy as np
from core.yolo_detector import YOLOPersonDetector

def test_detector_initialization():
    detector = YOLOPersonDetector(
        primary_model_path="models/yolo11n.pt",
        fallback_model_path="models/yolov8n.pt",
        confidence_threshold=0.50,
        device_mode="cpu"
    )
    assert detector.model is not None
    assert detector.active_model_name != "none"

def test_detector_inference_on_blank():
    detector = YOLOPersonDetector(device_mode="cpu")
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(blank_frame)
    assert isinstance(detections, list)
    # Blank frame should not detect persons
    assert len(detections) == 0

def test_detector_format_for_deepsort():
    detector = YOLOPersonDetector(device_mode="cpu")
    mock_detections = [{
        "box_xyxy": [10, 20, 110, 220],
        "box_ltwh": [10, 20, 100, 200],
        "confidence": 0.88,
        "class_id": 0,
        "class_name": "person"
    }]
    formatted = detector.format_for_deepsort(mock_detections)
    assert len(formatted) == 1
    box, conf, cls_name = formatted[0]
    assert box == [10, 20, 100, 200]
    assert conf == 0.88
    assert cls_name == "person"

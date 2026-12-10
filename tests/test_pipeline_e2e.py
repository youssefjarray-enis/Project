"""End-to-End integration test for the full 6-stage surveillance pipeline."""
import os
import yaml
import pytest
from core.pipeline import SurveillancePipeline
from database.database import DatabaseManager

def test_pipeline_execution():
    db = DatabaseManager(db_path="storage/test_pipeline.db", schema_path="database/schema.sql")

    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    with open("config/thresholds.yaml", "r", encoding="utf-8") as f:
        thresholds = yaml.safe_load(f)

    # Force CPU for test portability
    settings["system"]["device_mode"] = "cpu"

    pipeline = SurveillancePipeline(
        camera_id="test_demo_cam",
        source="storage/synthetic_demo.mp4",
        camera_name="Test Demo Aisle",
        settings_config=settings,
        thresholds_config=thresholds,
        db_manager=db
    )

    try:
        # Process 15 frames
        frames_processed = 0
        for _ in range(15):
            ret, frame, telemetry = pipeline.process_single_frame()
            if ret and frame is not None:
                frames_processed += 1
                assert frame.shape == (720, 1280, 3)
                assert "fps" in telemetry
                assert "latency_ms" in telemetry
                assert "person_count" in telemetry
                assert "detected_objects_count" in telemetry
                assert "touched_objects_count" in telemetry
                assert "hand_object_touches" in telemetry
                assert "object_object_touches" in telemetry
                assert "concealed_objects_count" in telemetry
                assert "concealed_objects" in telemetry

        assert frames_processed == 15
        print(f"End-to-End Pipeline test passed! Processed {frames_processed} frames. Latency: {pipeline.processing_latency_ms:.1f}ms")

    finally:
        pipeline.release()
        if os.path.exists("storage/test_pipeline.db"):
            try:
                os.remove("storage/test_pipeline.db")
            except Exception:
                pass

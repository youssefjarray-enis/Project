"""Tests for automatic FPS-based frame threshold adaptation."""
import os
import tempfile
import copy
import cv2
import numpy as np
import yaml

from core.video_capture import VideoCaptureStream
from core.pipeline import SurveillancePipeline
from database.database import DatabaseManager


def _create_dummy_video(path: str, fps: float, num_frames: int = 6):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (320, 240))
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(num_frames):
        writer.write(frame)
    writer.release()


def _load_configs():
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    with open("config/thresholds.yaml", "r", encoding="utf-8") as f:
        thresholds = yaml.safe_load(f)
    settings["system"]["device_mode"] = "cpu"
    return settings, thresholds


def test_video_capture_reports_source_fps():
    fd, video_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        _create_dummy_video(video_path, fps=60.0)
        stream = VideoCaptureStream(source=video_path, camera_id="test_60fps", target_resolution=None)
        try:
            assert abs(stream.source_fps - 60.0) < 0.5
            assert abs(stream.stream_fps - 60.0) < 0.5
        finally:
            stream.release()
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)


def test_pipeline_scales_thresholds_for_60fps_and_15fps():
    base_settings, thresholds = _load_configs()
    fd_60, vid_60 = tempfile.mkstemp(suffix=".mp4")
    fd_15, vid_15 = tempfile.mkstemp(suffix=".mp4")
    fd_db, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd_60)
    os.close(fd_15)
    os.close(fd_db)

    try:
        _create_dummy_video(vid_60, fps=60.0)
        _create_dummy_video(vid_15, fps=15.0)
        db = DatabaseManager(db_path=db_path, schema_path="database/schema.sql")

        # 60 FPS -> 2.0x reference (30 FPS)
        p60 = SurveillancePipeline(
            camera_id="cam_60",
            source=vid_60,
            camera_name="60FPS Cam",
            settings_config=copy.deepcopy(base_settings),
            thresholds_config=copy.deepcopy(thresholds),
            db_manager=db,
        )
        try:
            assert abs(p60.fps_scale - 2.0) < 0.05
            assert p60.concealment_tracker.min_touch_frames == 4
            assert p60.concealment_tracker.disappear_confirm_frames == 8
            assert p60.concealment_tracker.near_body_stable_frames == 16
            assert p60.concealment_tracker.concealment_hold_frames == 30
            assert p60.filter.window_size == 30
            assert p60.filter.min_interaction_frames == 6
            assert p60.classifier.min_dwell_by_behavior["pocket_score"] == 8
            assert p60.pose_eval_window == 30
        finally:
            p60.release()

        # 15 FPS -> 0.5x reference (30 FPS)
        p15 = SurveillancePipeline(
            camera_id="cam_15",
            source=vid_15,
            camera_name="15FPS Cam",
            settings_config=copy.deepcopy(base_settings),
            thresholds_config=copy.deepcopy(thresholds),
            db_manager=db,
        )
        try:
            assert abs(p15.fps_scale - 0.5) < 0.05
            assert p15.concealment_tracker.min_touch_frames == 1
            assert p15.concealment_tracker.disappear_confirm_frames == 2
            assert p15.concealment_tracker.near_body_stable_frames == 4
            assert p15.concealment_tracker.concealment_hold_frames == 8
            assert p15.filter.window_size == 8
            assert p15.filter.min_interaction_frames == 2
            assert p15.classifier.min_dwell_by_behavior["pocket_score"] == 2
            assert p15.pose_eval_window == 8
        finally:
            p15.release()

        # Disabled auto_scale -> stays 1.0x
        disabled_settings = copy.deepcopy(base_settings)
        disabled_settings["system"]["auto_scale_thresholds_by_fps"] = False
        p_off = SurveillancePipeline(
            camera_id="cam_off",
            source=vid_60,
            camera_name="Disabled Scale Cam",
            settings_config=disabled_settings,
            thresholds_config=copy.deepcopy(thresholds),
            db_manager=db,
        )
        try:
            assert p_off.fps_scale == 1.0
            assert p_off.concealment_tracker.disappear_confirm_frames == 4
            assert p_off.concealment_tracker.near_body_stable_frames == 8
            assert p_off.filter.window_size == 15
        finally:
            p_off.release()
    finally:
        for p in (vid_60, vid_15, db_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

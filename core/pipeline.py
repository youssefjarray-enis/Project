"""Master 6-Stage Computer Vision Pipeline for VisShop AI."""
import time
import logging
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

from core.video_capture import VideoCaptureStream
from core.yolo_detector import YOLOPersonDetector
from core.deepsort_tracker import MultiPersonTracker
from core.pose_estimator import PoseEstimator
from core.action_classifier import KinematicRuleBehaviorClassifier
from core.false_alert_filter import FalseAlertFilter
from core.alert_manager import AlertManager
from core.overlay import VideoOverlayRenderer
from core.object_touch_detector import ObjectTouchDetector
from core.concealment_tracker import ObjectConcealmentTracker, BAG_CLASSES
from database.database import DatabaseManager

logger = logging.getLogger("VisShopAI.Pipeline")

class SurveillancePipeline:
    """End-to-end 6-stage video processing pipeline with object and pose interaction."""

    def __init__(
        self,
        camera_id: str,
        source: Any,
        camera_name: str,
        settings_config: Dict[str, Any],
        thresholds_config: Dict[str, Any],
        db_manager: DatabaseManager
    ):
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.settings = settings_config
        self.thresholds = thresholds_config
        self.db = db_manager

        # Operational state
        self.is_running: bool = False
        self.is_paused: bool = False

        # Metrics
        self.current_fps: float = 0.0
        self.processing_latency_ms: float = 0.0

        # Stage 1: Video Capture (preserves native aspect ratio for video files)
        is_file = isinstance(source, str) and not (source.startswith("rtsp://") or source.startswith("http://") or source.isdigit())
        native_res = None if is_file else (1280, 720)

        self.capture = VideoCaptureStream(
            source=source,
            camera_id=camera_id,
            target_resolution=native_res
        )

        # Adapt frame-count thresholds proportionally to the source video's FPS (calibrated at 30 FPS)
        sys_cfg = self.settings.get("system", {})
        self.source_fps: float = float(self.capture.source_fps)
        auto_scale_fps = bool(sys_cfg.get("auto_scale_thresholds_by_fps", True))
        reference_fps = float(sys_cfg.get("reference_fps", 30.0))
        if auto_scale_fps and reference_fps > 0 and self.source_fps > 0:
            self.fps_scale: float = max(0.25, min(4.0, self.source_fps / reference_fps))
        else:
            self.fps_scale: float = 1.0

        # Stage 2: YOLO Detector (Person, Bags, Retail Items)
        det_cfg = self.settings.get("detection", {})
        self.detector = YOLOPersonDetector(
            primary_model_path=det_cfg.get("primary_model", "models/yolo11n.pt"),
            fallback_model_path=det_cfg.get("fallback_model", "models/yolov8n.pt"),
            confidence_threshold=float(det_cfg.get("confidence_threshold", 0.25)),
            iou_threshold=float(det_cfg.get("iou_threshold", 0.45)),
            target_classes=det_cfg.get("target_classes", "all"),
            device_mode=sys_cfg.get("device_mode", "auto")
        )

        # Stage 3: DeepSORT Tracker
        trk_cfg = self.settings.get("tracking", {})
        self.tracker = MultiPersonTracker(
            max_age=self._scale_frames(trk_cfg.get("max_age", 30), min_frames=5),
            n_init=self._scale_frames(trk_cfg.get("n_init", 2), min_frames=1),
            nn_budget=trk_cfg.get("nn_budget", 100),
            max_cosine_distance=float(trk_cfg.get("max_cosine_distance", 0.3)),
            embedder=trk_cfg.get("embedder", "mobilenet")
        )

        # Stage 4: MediaPipe Pose Estimator & Skeleton (per-person ROI crop)
        pose_cfg = self.settings.get("pose", {})
        is_gpu = (self.detector.device == "cuda")
        self.pose_eval_window: int = self._scale_frames(pose_cfg.get("eval_window_frames", 15), min_frames=4)
        self.pose_estimator = PoseEstimator(
            static_image_mode=bool(pose_cfg.get("static_image_mode", True)),
            model_complexity=int(pose_cfg.get("model_complexity", 1)),
            min_detection_confidence=float(pose_cfg.get("min_detection_confidence", 0.3)),
            min_tracking_confidence=float(pose_cfg.get("min_tracking_confidence", 0.3)),
            adaptive_frame_skipping=pose_cfg.get("adaptive_frame_skipping", False),
            frame_interval_cpu=pose_cfg.get("pose_frame_interval_cpu", 1),
            frame_interval_gpu=pose_cfg.get("pose_frame_interval_gpu", 1),
            is_gpu=is_gpu,
            use_roi_crop=bool(pose_cfg.get("use_roi_crop", True)),
            roi_padding=float(pose_cfg.get("roi_padding", 0.15)),
            history_length=self._scale_frames(pose_cfg.get("history_length", 30), min_frames=6),
        )

        # Stage 5: Action Classifier parameterized from thresholds.yaml
        self.classifier = KinematicRuleBehaviorClassifier.from_thresholds_config(
            self.thresholds,
            fps_scale=self.fps_scale,
        )

        # Stage 6: False Alert Filter & Alert Manager & Overlay
        flt_cfg = self.settings.get("filter", {})
        conceal_cfg = self.thresholds.get("object_concealment", {})
        sticky_suspicious = bool(
            flt_cfg.get("sticky_suspicious", conceal_cfg.get("sticky_suspicious", True))
        )

        scaled_window = self._scale_frames(flt_cfg.get("sliding_window_size", 15), min_frames=3)
        scaled_min_interaction = min(
            scaled_window,
            self._scale_frames(flt_cfg.get("min_interaction_frames", 3), min_frames=1),
        )
        self.filter = FalseAlertFilter(
            window_size=scaled_window,
            activation_threshold=float(flt_cfg.get("hysteresis_activation", 0.65)),
            deactivation_threshold=float(flt_cfg.get("hysteresis_deactivation", 0.35)),
            cooldown_seconds=float(flt_cfg.get("cooldown_seconds", 3.0)),
            min_interaction_frames=scaled_min_interaction,
            sticky_active=sticky_suspicious,
        )

        self.alert_manager = AlertManager(
            db_manager=self.db,
            thresholds_config=self.thresholds,
            snapshot_dir=self.settings.get("storage", {}).get("snapshot_dir", "storage/snapshots"),
            sticky_suspicious=sticky_suspicious,
        )

        touch_cfg = self.settings.get("object_touch", {})
        self.touch_detector = ObjectTouchDetector(
            enabled=touch_cfg.get("enabled", True),
            hand_touch_margin_px=float(touch_cfg.get("hand_touch_margin_px", 35.0)),
            hand_touch_margin_ratio=float(touch_cfg.get("hand_touch_margin_ratio", 0.04)),
            object_touch_margin_px=float(touch_cfg.get("object_touch_margin_px", 15.0)),
            min_hand_visibility=float(touch_cfg.get("min_hand_visibility", 0.25)),
            same_object_iou_threshold=float(touch_cfg.get("same_object_iou_threshold", 0.70)),
            min_touch_frames=self._scale_frames(touch_cfg.get("min_touch_frames", 1), min_frames=1),
            ignored_classes=det_cfg.get("ignored_object_classes")
        )

        self.concealment_tracker = ObjectConcealmentTracker(
            enabled=bool(conceal_cfg.get("enabled", True)),
            min_touch_frames=self._scale_frames(conceal_cfg.get("min_touch_frames", 2), min_frames=1),
            disappear_confirm_frames=self._scale_frames(conceal_cfg.get("disappear_confirm_frames", 4), min_frames=1),
            max_touch_gap_frames=self._scale_frames(conceal_cfg.get("max_touch_gap_frames", 45), min_frames=5),
            concealment_hold_frames=self._scale_frames(conceal_cfg.get("concealment_hold_frames", 15), min_frames=3),
            concealment_boost_score=float(conceal_cfg.get("concealment_boost_score", 0.90)),
            max_object_memory_frames=self._scale_frames(conceal_cfg.get("max_object_memory_frames", 90), min_frames=30),
            min_move_from_init_px=float(conceal_cfg.get("min_move_from_init_px", 25.0)),
            min_move_from_init_diag_ratio=float(conceal_cfg.get("min_move_from_init_diag_ratio", 0.45)),
            near_body_stable_frames=self._scale_frames(conceal_cfg.get("near_body_stable_frames", 8), min_frames=2),
            near_body_stability_tol=float(conceal_cfg.get("near_body_stability_tol", 0.15)),
            near_body_boost_score=float(conceal_cfg.get("near_body_boost_score", 0.85)),
            sticky_suspicious=sticky_suspicious,
        )

        logger.info(
            f"[{self.camera_id}] FPS adaptation: source={self.source_fps:.1f} FPS, "
            f"scale={self.fps_scale:.2f}x (ref={reference_fps:.1f}) | "
            f"touch>={self.concealment_tracker.min_touch_frames}f, "
            f"disappear>={self.concealment_tracker.disappear_confirm_frames}f, "
            f"near_body>={self.concealment_tracker.near_body_stable_frames}f, "
            f"window={self.filter.window_size}f"
        )

        self.overlay_renderer = VideoOverlayRenderer()

    def _scale_frames(self, base_frames: Any, min_frames: int = 1) -> int:
        """Scales a frame-count threshold calibrated at reference_fps to the active source FPS."""
        return max(min_frames, int(round(float(base_frames) * self.fps_scale)))

    def process_single_frame(self) -> Tuple[bool, Optional[np.ndarray], Dict[str, Any]]:
        """
        Executes one full iteration of the 6-stage pipeline.
        Returns:
            (success: bool, annotated_frame: Optional[np.ndarray], telemetry: Dict[str, Any])
        """
        if self.is_paused:
            time.sleep(0.05)
            return False, None, {"status": "paused"}

        t_start = time.perf_counter()

        # Stage 1: Capture
        ret, frame, frame_ts = self.capture.read_frame()
        if not ret or frame is None:
            return False, None, {"status": "no_frame"}

        # Stage 2: YOLO Detection
        raw_detections = self.detector.detect(frame)

        # Separate persons, bags, and all non-ignored retail items
        detected_bags = []
        detected_items = []
        for det in raw_detections:
            cls_name = str(det.get("class_name", "")).strip().lower()
            if not cls_name or cls_name in self.touch_detector.ignored_classes:
                continue
            if cls_name in BAG_CLASSES:
                detected_bags.append(det)
            else:
                detected_items.append(det)

        formatted_detections = self.detector.format_for_deepsort(raw_detections)

        # Stage 3: DeepSORT Tracking
        active_tracks = self.tracker.update(formatted_detections, frame)

        # Stage 4: Per-person ROI Pose Estimation
        # Keep alive tracks across brief 1-2 frame detection gaps until DeepSORT prunes them
        live_track_ids = list(self.tracker.tracks.keys())
        self.filter.cleanup_old_tracks(live_track_ids)
        self.pose_estimator.cleanup_old_tracks(live_track_ids)
        self.concealment_tracker.cleanup_old_tracks(live_track_ids)
        self.alert_manager.cleanup_old_tracks(live_track_ids)

        newly_flagged_alerts = []
        all_poses = []
        poses_by_track: Dict[int, Dict[str, Any]] = {}

        for track in active_tracks:
            tid = track["track_id"]
            bbox = track["box_xyxy"]
            pose_data = self.pose_estimator.process_person(frame, tid, bbox)
            if pose_data and pose_data.get("has_pose"):
                all_poses.append(pose_data)
                poses_by_track[tid] = pose_data

        # Stage 5a: Hand <-> Object and Object <-> Object touch detection
        touch_result = self.touch_detector.detect_touches(
            raw_detections=raw_detections,
            tracks=active_tracks,
            poses_by_track=poses_by_track,
            frame_shape=frame.shape[:2]
        )

        # Stage 5b: Track touched objects and detect concealment when a touched item disappears
        concealment_result = self.concealment_tracker.update(
            tracks=active_tracks,
            touch_result=touch_result,
            poses_by_track=poses_by_track,
            detected_bags=detected_bags,
            frame_shape=frame.shape[:2],
            current_time=frame_ts,
        )
        person_contexts = concealment_result["person_contexts"]

        # Stage 5c & 6: Object-Guided Behavior Classification, Filtering & Alerting
        for track in active_tracks:
            tid = track["track_id"]
            bbox = track["box_xyxy"]
            pose_data = poses_by_track.get(tid)
            person_ctx = person_contexts.get(tid)
            has_concealed = bool(person_ctx and person_ctx.get("concealed_objects"))

            if not pose_data and not has_concealed:
                continue

            history = self.pose_estimator.get_history(tid)
            recent_poses = history.get_recent(self.pose_eval_window) if history else ([pose_data] if pose_data else [])

            raw_scores = self.classifier.evaluate(
                tid,
                recent_poses,
                detected_bags=detected_bags,
                touch_context=person_ctx,
            )

            verdicts = self.filter.process(tid, raw_scores, current_time=frame_ts)

            events = self.alert_manager.process_verdicts(
                camera_id=self.camera_id,
                track_id=tid,
                bbox_xyxy=bbox,
                filter_verdicts=verdicts,
                current_frame=frame,
                timestamp=frame_ts,
                concealed_objects=person_ctx.get("concealed_objects") if person_ctx else None,
            )
            if events:
                newly_flagged_alerts.extend(events)

        # Stage 6: Video Overlay with Skeletons, Touched Objects & Telemetry
        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1000.0
        self.processing_latency_ms = latency_ms
        self.current_fps = self.capture.fps

        annotated = self.overlay_renderer.render(
            frame=frame,
            tracks=active_tracks,
            active_alerts=self.alert_manager.active_alerts,
            fps=self.current_fps,
            camera_name=self.camera_name,
            processing_ms=self.processing_latency_ms,
            detected_bags=detected_bags,
            detected_items=detected_items,
            all_poses=all_poses,
            touch_result=touch_result
        )

        telemetry = {
            "fps": round(self.current_fps, 1),
            "source_fps": round(self.source_fps, 1),
            "fps_scale": round(self.fps_scale, 3),
            "latency_ms": round(self.processing_latency_ms, 1),
            "person_count": len(active_tracks),
            "active_alerts_count": len(self.alert_manager.active_alerts),
            "new_alerts": newly_flagged_alerts,
            "device": self.detector.device,
            "detected_objects_count": len(touch_result["objects"]),
            "touched_objects_count": len(touch_result["touched_objects"]),
            "touched_objects": touch_result["touched_objects"],
            "hand_object_touches": touch_result["hand_object_touches"],
            "object_object_touches": touch_result["object_object_touches"],
            "concealed_objects_count": len(concealment_result["concealed_objects"]),
            "concealed_objects": concealment_result["concealed_objects"],
        }

        return True, annotated, telemetry

    def release(self):
        """Cleanly tears down all pipeline components."""
        self.is_running = False
        self.capture.release()
        self.pose_estimator.close()
        logger.info(f"Pipeline for {self.camera_id} cleanly released.")

# VisShop AI — System Architecture Specification

## 1. System Mission & Scope
VisShop AI is a modular, real-time retail surveillance assistance system engineered to monitor live camera feeds and recorded footage, track individuals non-biometrically, link hand-to-object interactions, and flag potentially suspicious concealment behaviors for human verification.

> **Responsible Deployment Notice:** VisShop AI is designed strictly as a security-assistance tool. It does not determine guilt or accuse individuals of theft, and it uses zero facial recognition. All alerts represent flagged behavioral anomalies (`pending_review`) presented to trained security operators for manual verification.

---

## 2. High-Level Modular Architecture

VisShop AI is organized into three decoupled layers:

```
+-----------------------------------------------------------------------------------+
|                               VisShop AI Application                              |
+-----------------------------------------------------------------------------------+
                                          |
                +-------------------------+-------------------------+
                |                                                   |
      [Core Vision Pipeline]                              [CLI & Configuration]
      (core/pipeline.py)                                            |
                |                                         - run_video.py (CLI / PyCharm)
   Stage 1: VideoCaptureStream                            - debug_video.py (Diagnostics)
   Stage 2: YOLOPersonDetector (80 COCO classes)          - config/settings.yaml
   Stage 3: MultiPersonTracker (DeepSORT)                 - config/thresholds.yaml
   Stage 4: PoseEstimator (MediaPipe Pose ROI)            - config/camera_config.yaml
   Stage 5: ObjectTouchDetector                           - docs/presentation.html
            ObjectConcealmentTracker
            KinematicRuleBehaviorClassifier
   Stage 6: FalseAlertFilter (4-Level + Sticky)
            AlertManager & VideoOverlayRenderer
                |                                                   |
                +-------------------------+-------------------------+
                                          |
                         +---------------------------------+
                         |   Persistence & Storage Layer   |
                         |  - SQLite (database/database.py)|
                         |  - Annotated JPEG Snapshots     |
                         |    (storage/snapshots/)         |
                         |  - Annotated Output Videos      |
                         +---------------------------------+
```

---

## 3. Core Layer Responsibilities

1. **Ingestion & Configuration Layer:**
   - `core/video_capture.py` handles USB webcams (`CAP_DSHOW` on Windows), RTSP streams, IP cameras, and local video files, automatically probing native `source_fps`.
   - `config/settings.yaml`, `config/thresholds.yaml`, and `config/camera_config.yaml` externalize all model paths, ignored COCO classes, touch margins, concealment rules, filter parameters, and retention policies.
2. **Vision & Behavioral Inference Layer (`SurveillancePipeline`):**
   - Orchestrates Stages 1–6 inside `process_single_frame()`.
   - Dynamically scales frame-count thresholds based on `fps_scale = clamp(source_fps / 30.0, 0.25, 4.0)` when `system.auto_scale_thresholds_by_fps` is enabled.
   - Exposes the abstract `BaseBehaviorClassifier` interface in `core/action_classifier.py` so supervised ML/DL models can replace `KinematicRuleBehaviorClassifier` without altering downstream stages.
   - Prunes stale per-track state across `FalseAlertFilter`, `PoseEstimator`, `ObjectConcealmentTracker`, and `AlertManager` whenever DeepSORT drops inactive tracks.
3. **Persistence & Evidence Layer:**
   - `database/database.py` manages thread-safe SQLite access (`threading.Lock`, foreign keys enabled) across 5 tables (`cameras`, `events`, `event_snapshots`, `system_settings`, `alert_status_history`).
   - `core/alert_manager.py` saves annotated JPEG snapshots on alert triggers and logs incident records with immutable status history.

---

## 4. Hardware Architecture & Acceleration
- **Perception Inference:** `YOLOPersonDetector` runs on PyTorch with automatic hardware sensing (`device_mode: "auto"` selects `cuda` if available, otherwise `cpu`), using `models/yolo11n.pt` with automatic fallback to `models/yolov8n.pt`.
- **DeepSORT Embedder:** `MultiPersonTracker` (`deep-sort-realtime`) uses a MobileNet feature extractor (`bgr=True`, `half=False`) for cosine-distance person association across short occlusions (`max_age: 30` at 30 FPS).
- **Per-Person ROI Pose Extraction:** `PoseEstimator` (`mp.solutions.pose.Pose`) runs in stateless `static_image_mode=True` on padded individual person crops (`roi_padding: 0.15`) so multiple subjects in the same frame do not interfere with each other's landmarks. Adaptive frame skipping (`adaptive_frame_skipping: false` by default; configurable `pose_frame_interval_cpu` / `pose_frame_interval_gpu`) is supported per track.
- **Planned Production Extensions:** See [AUDIT.md](../AUDIT.md) and [PLAN.md](../PLAN.md) for the roadmap covering asynchronous video ingestion, ByteTrack, ML/temporal classifiers (XGBoost, GRU, ST-GCN), FastAPI + WebSocket APIs, a React dashboard, and Docker/ONNX deployment.

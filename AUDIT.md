# VisShop AI — Comprehensive System Audit (Phase 0)
**Date:** November 12, 2026  
**Auditor:** Senior Computer Vision & MLOps Engineer  
**Scope:** Architecture, Perception Pipeline, Tracking, Feature Engineering, Classification, Storage, APIs, Frontend, Security, and Tests.

---

## 1. Executive Summary

VisShop AI currently exists as a functional prototype / proof-of-concept designed around a 6-stage heuristic surveillance pipeline using OpenCV, YOLOv11n/v8n, DeepSORT, MediaPipe Pose, SQLite, and a multi-page Streamlit dashboard. 

While the baseline achieves real-time inference on sample footage (`sac.mp4` ~16.6 FPS on CPU) and demonstrates core visual overlays and incident alerts, **it is not yet a production-grade, explainable, ML-powered system**. The behavioral decision-making relies entirely on hard-coded geometric heuristics without machine learning models, statistical calibration, multi-tracker abstraction, feature engineering pipelines, REST/WebSocket APIs, evidence video clipping, or modern web interfaces.

---

## 2. Inventory of Existing Assets

| Category | Component / File | Current Status & Role |
| :--- | :--- | :--- |
| **Pipeline Core** | `core/video_capture.py` | OpenCV synchronous reader. Reconnect logic present, but synchronous (blocks pipeline). |
| **Detection** | `core/yolo_detector.py` | Ultralytics YOLOv11n + YOLOv8n fallback. Detects person + 5 COCO classes. |
| **Tracking** | `core/deepsort_tracker.py` | `deep-sort-realtime` with MobileNet embedder. Hard dependency on setuptools `pkg_resources`. |
| **Pose** | `core/pose_estimator.py` | MediaPipe Pose (33 landmarks). Runs full-frame; lacks person-crop ROI batching. |
| **Classification** | `core/action_classifier.py` | 100% heuristic kinematic rules (distance thresholds). No trained ML models. |
| **False-Alert Filter** | `core/false_alert_filter.py`| 4-level filter (moving average, hysteresis, cooldown). Cooldown is static. |
| **Alerts & Storage** | `core/alert_manager.py` | Logs events to SQLite and saves single JPEG snapshots. No video evidence clips. |
| **Overlay** | `core/overlay.py` | OpenCV CPU drawing (green/red box, magenta banner, color-coded skeleton). |
| **Pipeline Runner** | `core/pipeline.py` | Monolithic synchronous coordinator executing stages 1 to 6. |
| **Database** | `database/database.py`, `models.py`, `schema.sql` | SQLite thread-safe manager with events, cameras, settings, audit history tables. |
| **Dashboard** | `app.py`, `dashboard/*.py` | 6-page Streamlit dashboard (Overview, Live, Alerts, Analytics, Cameras, Settings). |
| **Configuration** | `config/*.yaml` | `settings.yaml`, `thresholds.yaml`, `camera_config.yaml`. |
| **Models** | `models/yolo11n.pt`, `yolov8n.pt` | Pre-trained COCO object detectors (~12 MB total). |
| **Unit Tests** | `tests/test_*.py` (6 files) | 16 basic pytest unit tests passing. |

---

## 3. Detailed Component Audit & Technical Debt

### 3.1 Architecture & Code Structure
- **Monolithic & Flat Layout:** Code is split between `core/`, `dashboard/`, and root scripts (`app.py`, `run_video.py`, `debug_video.py`). It lacks the target enterprise layout:
  ```
  src/
    detection/
    tracking/
    pose/
    features/
    classifiers/
    fusion/
    alerts/
    api/
    utils/
  ```
- **Coupling:** `pipeline.py` directly instantiates concrete classes (`YOLOPersonDetector`, `MultiPersonTracker`, `PoseEstimator`, `KinematicRuleBehaviorClassifier`), violating Dependency Inversion (IoC). Switching tracker (e.g., DeepSORT to ByteTrack) or detector requires modifying core pipeline code.

### 3.2 Video Ingestion & Frame Dispatching
- **Synchronous Ingestion Bottleneck:** `VideoCaptureStream.read_frame()` executes synchronously on the inference thread. If camera FPS > processing FPS, video queues accumulate or latency increases uncontrollably on RTSP streams.
- **Missing Load-Adaptive Frame Dropping:** Under heavy computational load (multi-person crowds), frames are not intelligently dropped; the whole pipeline slows down proportionally.
- **Missing Asynchronous Producers:** No decoupled thread/process reading camera feeds into ring buffers.

### 3.3 Perception & Tracking
- **Single Tracker Limitation:** Only DeepSORT is available. DeepSORT requires neural re-ID embeddings on every track crop, creating significant CPU/GPU overhead. ByteTrack (which matches solely on motion and high/low detection confidence associations) is missing.
- **No Product / Object Tracking:** DeepSORT is only fed person boxes (`class_id == 0`). Handbags, backpacks, and retail products (bottles, electronics) are detected per-frame without persistent IDs. Therefore, **product disappearance after hand contact cannot be computed**.
- **MediaPipe Pose on Full Frame vs. Crops:** MediaPipe Pose currently runs on the full frame. In multi-person environments, MediaPipe Pose processes only one dominant person unless executed on cropped person bounding boxes (ROIs).
- **Hard-coded COCO Classes:** YOLO detector target classes are limited to `[0, 24, 26, 28, 39, 67]`. Other common retail theft items (boxes, apparel, cosmetics) are unrepresented.

### 3.4 Feature Engineering (The Critical Missing Layer)
- Currently, **there is zero dedicated feature engineering module**.
- The existing system computes rudimentary Euclidean distances between joints on the fly.
- Missing required production features:
  - Temporal derivatives: Hand velocity ($\Delta x / \Delta t$), acceleration ($\Delta^2 x / \Delta t^2$), and trajectory direction vectors.
  - Interaction geometry: Hand-to-product Euclidean distance, product-to-body distance.
  - Concealment zone proximities: Normalized distance of hands and products to waistband/hips, front/back pockets, backpack bounding volume, and inner coat/torso.
  - Object state tracking: Detection of product disappearance immediately following sustained hand contact.
  - High-risk zone analytics: Dwell time and loitering inside user-defined polygon ROIs (e.g., high-value liquor shelves or cosmetics displays).
  - Path analysis: Back-and-forth movement, loitering index, and backtracking along aisles.

### 3.5 Behavior Classification & ML
- **Zero Trained ML Models:** The existing `KinematicRuleBehaviorClassifier` is 100% rule-based heuristics.
- **Missing Tier A Model:** No tabular ML classifier (Random Forest / XGBoost) trained on engineered feature windows, with SHAP / feature importance output.
- **Missing Tier B Model:** No temporal sequence model (LSTM / GRU / 1D-CNN) processing keypoint trajectories over time.
- **Missing Tier C Model:** No image-based validation classifier for quick visual second-opinions.
- **Missing Tier D Fusion Layer:** No mathematical fusion engine (calibrated Platt/isotonic probabilities or weighted ensemble) combining rule heuristics + tabular ML + temporal model.

### 3.6 Alert Management & Outputs
- **Single JPEG Snapshots Only:** The alert manager only saves a single static `.jpg` frame when an alert fires. It **cannot export rolling video evidence clips** ($\pm 5$ seconds around the incident), which is required for security personnel review.
- **No Notification Dispatchers:** Missing SMTP email notifications, Telegram bots, SMS, and webhooks.
- **Missing Severity Categorization:** Alerts have confidence scores, but no discrete severity mapping (`Low`, `Medium`, `High`) based on interaction type and duration.
- **No Human-in-the-Loop Feedback Loop:** While database stores `status` (`pending_review`, `verified_suspicious`, `false_alarm`), there is no active retraining queue or automated dataset collector fed by operator feedback.

### 3.7 Backend & Frontend
- **No REST / WebSocket API:** There is no FastAPI service. No endpoints for `/process-video`, `/stream` (MJPEG/WebSocket), `/events`, `/events/{id}/feedback`, `/health`, `/config`, `/metrics`.
- **Streamlit Limitations:** Streamlit reruns scripts on interaction, makes real-time multi-camera streaming clunky, and lacks client-side interactive zone polygon drawing.
- **No React + Tailwind Frontend:** The enterprise frontend specification is completely unbuilt.

### 3.8 DevOps, MLOps & Reproducibility
- **No Docker Infrastructure:** No `Dockerfile`, no `docker-compose.yml` (api, frontend, worker), no `Makefile`.
- **No Experiment Tracking:** No Weights & Biases (W&B) or MLflow integration for model training runs.
- **No Datasets or Download Scripts:** No automated downloaders or converters for Kaggle Shoplifting or UCF-Crime datasets.
- **Data Leakage Risk:** No video-level grouping script (must split by video/scene 70/15/15, never random frame shuffle).
- **Repository Hygiene:** Committed SQLite database (`storage/visshop.db`), 50+ debug images (`storage/debug_frames/`), and test video binaries directly in workspace.

### 3.9 Security, Privacy & Ethics
- **No Anonymization / Privacy Protection:** Faces and bystander identities are unblurred in saved snapshots and streams.
- **No Authentication / Authorization:** Dashboard and database operations are completely unauthenticated (no JWT, no role separation between admin and operator).
- **Unencrypted Event Storage:** Snapshots and database records are stored in plaintext on disk.
- **Ethical Safeguards:** While user-facing text uses "Potential Concealment", audit trails and bias mitigation across lighting/demographics need formal verification.

---

## 4. Severity Assessment & Risk Matrix

| Risk / Gap | Severity | Impact | Mitigation Strategy |
| :--- | :---: | :--- | :--- |
| **No Machine Learning Models** | **Critical** | System relies only on heuristics; high false-alarm variance across camera angles. | Build feature extraction + train XGBoost & LSTM baselines with isotonic calibration. |
| **No FastAPI Backend** | **High** | Cannot integrate with external CCTV networks, web apps, or edge workers. | Implement asynchronous FastAPI service with WebSockets and Pydantic schemas. |
| **No React Frontend** | **High** | Streamlit cannot support low-latency multi-stream playback or polygon zone editing. | Build React + Tailwind dashboard with video player, live canvas, and alert queue. |
| **No Evidence Clips ($\pm 5$s)** | **Medium-High**| Operators cannot verify context of an alert without manual CCTV scrubbing. | Implement ring buffer in capture stream saving pre/post incident MP4 clips. |
| **Frame-Level Data Leakage** | **High** | High test accuracy on paper that collapses completely in real stores. | Enforce strict video/scene-level 70/15/15 splitting with validation checks. |
| **Missing ByteTrack** | **Medium** | DeepSORT is heavy on CPU; limits multi-camera scalability. | Implement pluggable `BaseTracker` with DeepSORT and ByteTrack implementations. |
| **Lack of Docker & CI** | **Medium** | Deployment drift across machines; environment setup friction. | Provide Dockerfile, docker-compose, CPU/GPU profiles, and GitHub Actions CI. |

---

## 5. Summary of Artifacts to Create / Refactor

1. **Architecture Migration:** Refactor code into clean `src/` modules adhering to single-responsibility and dependency inversion.
2. **Pluggable Tracker & Detector:** Abstract `BaseTracker` and `BaseDetector` interfaces supporting YOLOv8/v11 and DeepSORT/ByteTrack.
3. **Feature Engineering Engine:** 24+ spatio-temporal features extracted over rolling sliding windows.
4. **Behavior Classifiers:**
   - Tabular model: Random Forest & XGBoost with feature importance.
   - Temporal sequence model: PyTorch GRU/LSTM.
   - Calibrated Fusion Layer: combining rule kinematics + tabular ML + temporal model.
5. **Alert Engine with Rolling Ring Buffer:** Generates JSON log, snapshot, and $\pm 5$s MP4 evidence clip.
6. **FastAPI Backend:** Full REST + WebSocket streaming suite with Swagger documentation.
7. **React Dashboard:** Modern Tailwind UI with live CCTV, polygon zone editor, evidence video player, and feedback loop.
8. **Evaluation & Benchmark Suite:** Strict video-level metrics, PR-AUC, ROC-AUC, confusion matrices, latency benchmark, and ablation reports.
9. **Docker & MLOps Pipelines:** Containerized microservices, dataset preparation scripts, and automated training workflows.

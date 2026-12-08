# VisShop AI — Production Upgrade Phased Implementation Plan (PLAN.md)

**Project:** VisShop AI Production-Grade Explainable Shoplifting Detection System  
**Target Standard:** Enterprise Edge/Cloud Computer Vision, MLOps, Explainable AI  
**Author:** Senior Computer Vision & MLOps Engineer  

---

## Phased Delivery Roadmap Overview

Each phase is self-contained, tested, and ends with a checkpoint requiring user confirmation before proceeding. No working code will be broken or deleted without explicit prior approval.

```mermaid
flowchart TD
    P0["Phase 0: Audit & Technical Roadmap (Completed)"] --> P1["Phase 1: Project Restructure, Clean Layout & Baseline Hardening"]
    P1 --> P2["Phase 2: Video Ingestion, Pluggable Tracking & Multi-Person Pose"]
    P2 --> P3["Phase 3: Spatio-Temporal Feature Engineering Engine & Zone Analytics"]
    P3 --> P4["Phase 4: Modular ML Classifiers, Temporal Sequences & Calibrated Fusion"]
    P4 --> P5["Phase 5: Production Alert Engine, Evidence Clips & FastAPI Backend"]
    P5 --> P6["Phase 6: Modern React + Tailwind Surveillance Dashboard"]
    P6 --> P7["Phase 7: Dataset Ingestion, Strict Video-Level Evaluation & Ablations"]
    P7 --> P8["Phase 8: Edge Optimization (ONNX/TensorRT), Docker Containerization & Documentation"]
```

---

## Phase Breakdown

### Phase 1: Repository Refactor, Enterprise Layout & Baseline Hardening
*Objective:* Migrate the codebase cleanly into an enterprise layout (`src/`, `configs/`, `scripts/`, `tests/`) without breaking any existing functionality, retaining backward compatibility for PyCharm direct run and Streamlit demo.

- **Tasks:**
  1. Create target layout:
     ```
     src/
       __init__.py
       detection/
       tracking/
       pose/
       features/
       classifiers/
       fusion/
       alerts/
       api/
       utils/
     configs/
     scripts/
     tests/
     docs/
     frontend/
     ```
  2. Implement backward-compatible imports and migration shims so `run_video.py` and `app.py` continue functioning seamlessly.
  3. Clean up repository hygiene: update `.gitignore` to exclude `.db`, debug images, and large test video artifacts while keeping local copies.
  4. Centralize all configuration loading into a unified Pydantic settings module (`src/utils/config.py`) that reads YAML + `.env`.
- **Deliverables:** Reorganized repository, passing existing 16 unit tests, zero broken imports.
- **Checkpoint:** File changelog, test execution report, user approval.

---

### Phase 2: Asynchronous Video Ingestion, Pluggable Trackers & Scalable Pose
*Objective:* Solve the camera ingestion bottleneck, introduce an abstract tracker interface supporting both DeepSORT and ByteTrack, and implement person-crop ROI pose extraction for multi-person scaling.

- **Tasks:**
  1. **Async Video Ingestion (`src/utils/video_stream.py`):**
     - Threaded producer-consumer frame grabber using OpenCV.
     - Ring buffer with load-adaptive frame dropping when downstream inference drops below feed FPS.
     - Support for RTSP, USB webcam, IP camera, and local video files.
  2. **Pluggable Tracker Architecture (`src/tracking/`):**
     - Define abstract interface `BaseTracker`.
     - Implement `DeepSortTracker` (wrapping deep-sort-realtime with clean fallback).
     - Implement lightweight `ByteTracker` (fast Kalman filter + IoU association without heavy neural re-ID), pluggable via config switch (`tracking.tracker_type: "bytetrack" | "deepsort"`).
     - Track both persons (`class 0`) and merchandise/bags (`classes 24, 26, 28, 39, ...`) to enable persistent object interaction tracking.
  3. **Multi-Person Pose Estimator (`src/pose/pose_extractor.py`):**
     - Scalable person ROI cropping with aspect ratio preservation (padding/letterboxing).
     - MediaPipe Pose extraction (33 landmarks) per tracked person crop with normalized body scale.
     - Occlusion-aware landmark filtering and temporal joint velocity estimation.
- **Deliverables:** New `BaseTracker`, `ByteTracker`, async video reader, per-crop pose extractor, unit tests in `tests/test_tracking.py` and `tests/test_pose.py`.
- **Checkpoint:** Benchmark comparison (DeepSORT vs ByteTrack FPS and latency), test pass report, user approval.

---

### Phase 3: Spatio-Temporal Feature Engineering Engine & Zone Analytics
*Objective:* Build the dedicated feature engineering engine that extracts rich, physically explainable geometric and dynamic signals over rolling temporal sliding windows.

- **Tasks:**
  1. **Kinematic Dynamics:**
     - Hand velocity ($v = \Delta \mathbf{p} / \Delta t$) and acceleration ($a = \Delta v / \Delta t$) for left and right wrists.
     - Trajectory direction vectors and motion jerkiness.
  2. **Interaction Geometry & Concealment Zones:**
     - Euclidean distances: Wrist-to-product, Product-to-body center.
     - Dynamic Concealment Zones derived from pose landmarks:
       - Waistband / hip pockets
       - Jacket / under-clothing torso zone
       - Shoulder / backpack zone
       - Handbag / flank zone
  3. **Object State Tracking:**
     - Product disappearance detection: Flag when a tracked product bounding box vanishes immediately after sustained hand contact.
  4. **Spatial Polygon High-Risk Zones & Loitering:**
     - Point-in-polygon algorithm (`cv2.pointPolygonTest` / Shapely) supporting user-configurable arbitrary 2D polygons (e.g., jewelry counter, liquor shelf).
     - Per-person dwell time, loitering score, and stationary threshold tracking.
  5. **Path Analysis:**
     - Backtracking metric: Ratio of net displacement to total path length over a rolling $N$-frame window (detects pacing/scanning behavior).
- **Deliverables:** `src/features/feature_extractor.py`, `src/features/zone_manager.py`, unit tests verifying feature mathematical properties (`tests/test_features.py`).
- **Checkpoint:** Feature table output on sample footage, test report, user approval.

---

### Phase 4: Modular ML Classifiers, Temporal Sequences & Calibrated Fusion
*Objective:* Replace pure heuristics with a multi-tiered, explainable machine learning architecture with calibrated confidence scores.

- **Tasks:**
  1. **Tier A — Tabular Feature Classifier (`src/classifiers/tabular_classifier.py`):**
     - Random Forest and XGBoost classifiers trained on engineered feature vectors.
     - Feature importance output (Tree SHAP / Gini importance) to explain *why* an alert fired.
  2. **Tier B — Temporal Sequence Classifier (`src/classifiers/temporal_classifier.py`):**
     - PyTorch GRU / 1D-CNN model processing continuous joint coordinate sequences ($T \times D$).
     - Captures complex motion patterns that single-window aggregations miss.
  3. **Tier C — Visual Classifier / Second Opinion (`src/classifiers/image_classifier.py`):**
     - Lightweight YOLOv8-cls or MobileNet classifier operating on the person ROI crop at peak interaction frame.
  4. **Tier D — Calibrated Fusion Layer (`src/fusion/fusion_engine.py`):**
     - Combines Rule-based Heuristic + Tabular ML + Temporal Model + Visual Classifier.
     - Probability calibration using Platt Scaling (Logistic Regression) or Isotonic Regression to guarantee that a 0.85 score corresponds to an actual 85% empirical likelihood.
     - Produces unified suspicion score $\in [0.0, 1.0]$ with an explainability payload (top contributing factors).
- **Deliverables:** `src/classifiers/`, `src/fusion/`, model training utilities, unit tests (`tests/test_classifiers.py`, `tests/test_fusion.py`).
- **Checkpoint:** Feature importance chart, calibration curves, classification benchmark, user approval.

---

### Phase 5: Production Alert Engine, Evidence Video Clips & FastAPI Backend
*Objective:* Build an enterprise alert dispatcher with video evidence clipping and an asynchronous FastAPI REST + WebSocket backend.

- **Tasks:**
  1. **Advanced Alert Engine (`src/alerts/alert_engine.py`):**
     - Multi-level temporal smoothing (hysteresis with $N$ consecutive positive windows).
     - Cooldown anti-spam per person track ID and behavior category.
     - Severity mapping: `LOW` (0.60–0.74), `MEDIUM` (0.75–0.89), `HIGH` ($\ge 0.90$).
  2. **Evidence Video Clip Generator (`src/alerts/evidence_recorder.py`):**
     - Rolling circular video buffer maintaining recent frames in memory/temporary disk.
     - Automatically exports a $\pm 5$ second MP4 evidence clip whenever a confirmed alert is triggered.
  3. **Notification Dispatchers (`src/alerts/notifiers/`):**
     - SMTP Email notification with attached snapshot and incident metadata.
     - Extensible Webhook dispatcher (JSON payload) for external security systems, Slack, or Telegram.
  4. **FastAPI Asynchronous Backend (`src/api/`):**
     - `/health`: Service health and hardware status.
     - `/config`: Read and dynamically update runtime thresholds and zones.
     - `/events`: Paginated search, filter by severity, camera, and date range.
     - `/events/{id}`: Detailed event data with snapshot and evidence video clip URL.
     - `/events/{id}/feedback`: Human-in-the-loop review (verify suspicious / mark false alarm / notes) for retraining dataset curation.
     - `/process-video`: Asynchronous background processing of uploaded video files.
     - `/stream/{camera_id}`: Live annotated video stream via WebSocket and MJPEG.
     - `/metrics`: System telemetry (FPS, latency, camera statuses, alert counts).
- **Deliverables:** `src/alerts/`, `src/api/`, Pydantic schemas, evidence clipping engine, API test suite (`tests/test_api.py`).
- **Checkpoint:** Swagger API interactive documentation test, sample evidence clip validation, user approval.

---

### Phase 6: Modern React + Tailwind Surveillance Dashboard
*Objective:* Build an enterprise-grade web application to replace the Streamlit prototype for security operators.

- **Tasks:**
  1. **Frontend Architecture (`frontend/`):**
     - React 18 + Vite + TypeScript + Tailwind CSS + Lucide Icons + Recharts / Chart.js.
  2. **Dashboard Views:**
     - **Live CCTV Grid:** Multi-camera view with real-time video streaming, bounding boxes, skeletons, and alert indicators.
     - **Interactive Zone Editor:** Canvas interface allowing operators to draw and edit polygon high-risk zones directly on camera snapshots.
     - **Video Analysis Tab:** Drag-and-drop video file uploader with progress bar and instant playback of annotated results.
     - **Incident Review Queue (Human-in-the-Loop):** Alert list with severity filters, side-by-side evidence video clip player ($\pm 5$s), explainability breakdown (top contributing factors), and "Verify" / "Dismiss" action buttons.
     - **Analytics & BI:** Alert trends over time, heatmaps by camera location, distribution by behavior category.
     - **System Configuration:** Dynamic sliders for thresholds, cooldowns, email alerts, and dark/light mode toggle.
  3. **Streamlit Preservation:** Retain the Streamlit app (`app.py`) as a lightweight, zero-dependency local demo.
- **Deliverables:** Fully built React frontend in `frontend/`, production build scripts, integration with FastAPI backend.
- **Checkpoint:** UI walkthrough, interactive event review demonstration, user approval.

---

### Phase 7: Dataset Ingestion, Strict Video-Level Evaluation & Ablations
*Objective:* Establish an empirical benchmarking pipeline that prevents data leakage and computes honest, scientific metrics.

- **Tasks:**
  1. **Dataset Ingestion Scripts (`scripts/datasets/`):**
     - Kaggle Shoplifting Dataset and UCF-Crime subset download/conversion scripts into standard format.
     - Dataset card documentation (`docs/data_card.md`) covering licensing, resolution, lighting, and class balance.
  2. **Leakage-Free Dataset Splitting:**
     - Enforce strict **video/scene-level splitting** (70% Train, 15% Validation, 15% Test). Guarantee that frames from the same camera recording never appear in both train and test splits.
  3. **Comprehensive Metric Suite (`scripts/evaluate.py`):**
     - Video-level and event-level metrics: Precision, Recall, $F_1$, PR-AUC, ROC-AUC, Confusion Matrix.
     - False Alarms per Camera-Hour (FA/hr) and Time-to-Detection (latency in seconds).
     - Sanity checking: Flag if ROC-AUC $\le 0.55$ (identifying unlearning or random guessing).
  4. **Ablation Studies:**
     - Model comparison: Heuristic vs Tabular ML vs Temporal Model vs Calibrated Fusion.
     - Detector comparison: YOLOv8n vs YOLOv8s vs YOLOv11n on target footage.
  5. **Generate `EVALUATION.md`:**
     - Complete report with PR/ROC curves, confusion matrices, latency breakdowns, and false-positive/negative failure case analysis.
- **Deliverables:** Dataset scripts, evaluation pipeline, `EVALUATION.md`, failure case gallery.
- **Checkpoint:** Comprehensive empirical evaluation report review, user approval.

---

### Phase 8: Performance Optimization (ONNX/FP16), Docker & Production Documentation
*Objective:* Optimize for $\ge 25$ FPS on GPU and high CPU efficiency, containerize the entire stack, and produce exhaustive documentation.

- **Tasks:**
  1. **Inference Acceleration:**
     - Export YOLO and ML models to ONNX Runtime with FP16 precision.
     - Per-stage latency profiling script (`scripts/benchmark_latency.py`).
     - Jetson / Edge deployment profile guidelines.
  2. **Privacy & Security Hardening:**
     - Optional face blurring / anonymization filter (`cv2.GaussianBlur` on detected face landmarks).
     - Configurable data retention cleanup job (`cron` or background task).
     - JWT authentication and role-based access control (Admin vs Security Operator).
  3. **Containerization & Deployment:**
     - `Dockerfile` (multi-stage build for API and Worker).
     - `Dockerfile.frontend` (Nginx + static React build).
     - `docker-compose.yml` orchestrating API, Worker, Frontend, and SQLite/PostgreSQL storage.
     - `Makefile` with convenience commands (`make build`, `make test`, `make run`, `make eval`).
  4. **Documentation:**
     - Updated comprehensive `README.md` with Mermaid architecture diagram, API docs, deployment guide, and troubleshooting.
     - `CHANGELOG.md` tracking all version upgrades.
- **Deliverables:** Container images, Docker compose file, benchmark reports, complete documentation.
- **Checkpoint:** Full stack operational test, final review and handoff.

---

## 3. Strict Operating Rules
1. **Zero Fabrication:** Never fabricate accuracy numbers or benchmark metrics. If datasets or GPUs are unavailable, explicit instructions and reproducible scripts will be provided.
2. **Incremental Stability:** All tests must pass at every phase boundary before proceeding to the next.
3. **No Destructive Action:** No existing working files (`sac.mp4`, `models/`, `database/`) will be deleted without explicit confirmation.
4. **All Configurations in YAML/ENV:** Zero hardcoded thresholds, paths, or credentials.

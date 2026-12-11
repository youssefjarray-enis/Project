# VisShop AI — Real-Time Retail Surveillance & Concealment Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/YOLO-v11n%20%7C%20v8n-red.svg)](https://docs.ultralytics.com/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-green.svg)](https://developers.google.com/mediapipe)
[![DeepSORT](https://img.shields.io/badge/Tracking-DeepSORT-orange.svg)](https://github.com/levan92/deep_sort_realtime)
[![Tests](https://img.shields.io/badge/pytest-34%20passed-brightgreen.svg)](#3-run-automated-test-suite)

VisShop AI is a modular, real-time computer vision system engineered for retail surveillance assistance. It monitors video streams and recorded footage, tracks individuals across scenes without biometric identification, extracts per-person body and hand keypoints, links hand-to-object contact and object disappearance, and flags potentially suspicious concealment behaviors for human security verification.

> **Responsible AI Notice:** VisShop AI flags behavioral anomalies for operator review. It does not declare guilt, accuse individuals of theft, or employ facial recognition. Every alert represents a potential incident requiring human confirmation.

---

## Key Features

- **Six-Stage Core Vision Pipeline (`core/pipeline.py`):**
  1. **Video Ingestion (`core/video_capture.py`):** Supports USB webcams (`CAP_DSHOW` on Windows), RTSP streams, IP cameras, and offline video files with automatic reconnection and native `source_fps` detection. Video files preserve their native aspect ratio and resolution; live streams normalize to `1280x720`.
  2. **YOLO Object & Person Detection (`core/yolo_detector.py`):** YOLOv11n primary detector with automatic fallback to YOLOv8n (`confidence_threshold: 0.30`, `iou_threshold: 0.45`). Detects all 80 COCO classes (`target_classes: "all"`) and separates persons, bags (`backpack`, `handbag`, `suitcase`), and retail items while filtering out stationary/environmental classes listed in `ignored_object_classes` (chairs, tables, vehicles, appliances, etc.).
  3. **Multi-Person Tracking (`core/deepsort_tracker.py`):** DeepSORT with MobileNet appearance embeddings (`max_age: 30`, `n_init: 2`, `max_cosine_distance: 0.3`) assigning non-biometric `Track #ID` identifiers and maintaining trajectory histories across occlusions.
  4. **Per-Person ROI Pose Analysis (`core/pose_estimator.py`):** Runs MediaPipe Pose (`mp.solutions.pose`) independently on padded per-person ROI crops (`roi_padding: 0.15`, `static_image_mode: true`) to extract 17 body/hand landmarks (`nose`, shoulders, elbows, wrists, pinkies, indices, thumbs, hips, knees) with proportional hip-occlusion fallback.
  5. **Object-Guided Concealment & Kinematic Behavior Engine:**
     - **5a. Object Touch Detection (`core/object_touch_detector.py`):** Detects hand-to-object contact using wrist/finger/estimated-palm keypoints (`max(35px, 0.04 * frame_diag)`) and object-to-object contact (`15px` edge margin with `0.70` IoU duplicate-label suppression).
     - **5b. Object Concealment Tracker (`core/concealment_tracker.py`):** Assigns persistent object IDs and records initial scene positions to evaluate two high-precision criteria:
       - `near_body_stable` (boost `0.85`): Object displaced from its initial shelf/scene position (`>= max(25px, 0.45 * diag)` and `IoU < 0.60`), brought near the person's torso/carried bag, and kept stable for `8` frames (at 30 FPS).
       - `hidden` (boost `0.90`): Touched or body-proximate object (`min_touch_frames: 2`) disappears for `4` frames inside the person/bag region away from frame borders (`12px` margin).
       - `sticky_suspicious`: Once a track triggers suspicion, it stays latched in `Suspicious` until leaving the scene.
     - **5c. Scale-Invariant Kinematic Classifier (`core/action_classifier.py`):** Normalizes wrist-to-body distances by torso height (`REFERENCE_TORSO_HEIGHT = 0.35`), fuses kinematic dwell scores with `concealment_boosts`, and caps pose-only scores without object/bag interaction at `0.55` (`pose_only_max_score`) to suppress false positives.
  6. **Four-Level False Alert Filter, FPS Adaptation & Overlay:**
     - **4-Level Filter (`core/false_alert_filter.py`):** Level 1 minimum observations (`3` frames), Level 2 Weighted Moving Average (`15`-frame sliding window), Level 3 hysteresis (`activation: 0.60`, `deactivation: 0.35`, with `sticky_active: true`), and Level 4 cooldown anti-spam (`3.0` seconds per track/behavior).
     - **Automatic FPS Adaptation (`core/pipeline.py`):** Calibrated at `reference_fps: 30.0`, frame-count thresholds automatically scale by `fps_scale = clamp(source_fps / 30.0, 0.25, 4.0)` (e.g., `2.0x` at 60 FPS, `0.5x` at 15 FPS).
     - **Alert Persistence & HUD Overlay (`core/alert_manager.py`, `core/overlay.py`):** Saves annotated JPEG snapshots to `storage/snapshots/`, logs incidents to SQLite (`storage/visshop.db`), and renders Green (`Normal`) / Red (`Suspicious`) bounding boxes, Magenta status badges, `[HIDDEN: <OBJECT>]` tags, color-coded skeletons, cyan/orange object boxes (`TOUCHED: <OBJECT>`), yellow contact links, and a `LIVE | FPS` HUD badge.

- **Target Behaviors & Configured Thresholds (`config/thresholds.yaml`):**
  | Behavior Category | Alert Threshold | Min Dwell Frames (30 FPS) | Proximity Threshold |
  |---|---|---|---|
  | **Pocket Concealment** (`pocket_concealment`) | `0.65` | `4` | `0.22` (hip) |
  | **Under-Clothing Concealment** (`under_clothing_concealment`) | `0.65` | `4` | `0.22` (torso) |
  | **Backpack Concealment** (`backpack_concealment`) | `0.68` | `4` | `0.25` (shoulder) |

---

## System Architecture

```
                                 [Video Source]
                        (USB Webcam / RTSP / Video File)
                                       │
                                       ▼
                 ┌───────────────────────────────────────────┐
                 │  Stage 1: VideoCaptureStream & FPS Probe  │
                 └─────────────────────┬─────────────────────┘
                                       ▼
                 ┌───────────────────────────────────────────┐
                 │  Stage 2: YOLOv11n / YOLOv8n Detector     │
                 │   (Persons + Bags + 80 COCO Items - Ign.) │
                 └─────────────────────┬─────────────────────┘
                                       ▼
                 ┌───────────────────────────────────────────┐
                 │  Stage 3: DeepSORT Multi-Person Tracker   │
                 │         (MobileNet Re-ID Embeddings)      │
                 └─────────────────────┬─────────────────────┘
                                       ▼
                 ┌───────────────────────────────────────────┐
                 │  Stage 4: Per-Person ROI PoseEstimator    │
                 │       (MediaPipe Pose + Hip Fallback)     │
                 └─────────────────────┬─────────────────────┘
                                       ▼
                 ┌───────────────────────────────────────────┐
                 │  Stage 5: Touch, Concealment & Kinematics │
                 │  5a. ObjectTouchDetector (Hand/Obj Links) │
                 │  5b. ObjectConcealmentTracker (2 Rules)   │
                 │  5c. KinematicRuleBehaviorClassifier      │
                 └─────────────────────┬─────────────────────┘
                                       ▼
                 ┌───────────────────────────────────────────┐
                 │  Stage 6: 4-Level FalseAlertFilter        │
                 │  (Min Frames -> WMA -> Hysteresis -> CD)  │
                 └─────────────────────┬─────────────────────┘
                                       │
                   ┌───────────────────┴───────────────────┐
                   ▼                                       ▼
        ┌─────────────────────┐                 ┌─────────────────────┐
        │ VideoOverlayRenderer│                 │ AlertManager & DB   │
        │  & Output MP4/View  │                 │ (SQLite + Snapshots)│
        └─────────────────────┘                 └─────────────────────┘
```

---

## Installation & Quickstart

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12 (64-bit)
- Windows 10/11 or Linux
- Optional: NVIDIA GPU with CUDA for accelerated inference (`device_mode: "auto"` falls back cleanly to CPU)

### 2. Install Dependencies
```bash
python -m pip install -r requirements.txt
```
> **Note:** `deep-sort-realtime` requires `setuptools` (`pkg_resources`), and `mediapipe` requires `protobuf>=3.20.2,<5.0.0`. Both constraints are pinned in `requirements.txt` and guarded at runtime in `run_video.py`.

### 3. Run Automated Test Suite
```bash
python -m pytest tests/ -v
```
The test suite comprises **34 unit and integration tests** across 10 test modules validating YOLO detection, DeepSORT tracking, per-person ROI pose estimation, hand/object touch detection, object concealment tracking, scale-invariant kinematic classification, 4-level false-alert filtering, automatic 15/60 FPS threshold adaptation, SQLite CRUD/statistics, and end-to-end pipeline execution.

### 4. Run Video Processing Pipeline
```bash
# Process a sample input clip with live preview window
python run_video.py --input input/inout1.mp4 --output output/out.mp4 --show

# Run headless on the generated synthetic demo video on CPU
python run_video.py --input storage/synthetic_demo.mp4 --output output/demo_out.mp4 --no-show --device cpu
```
CLI options for `run_video.py`:
- `--input`, `-i`: Path to input video file (default: `sac.mp4`)
- `--output`, `-o`: Path to save annotated output video (default: `output_sac.mp4`)
- `--show` / `--no-show`: Toggle live OpenCV display window (default: `--show`; press `Q` or `ESC` to stop early)
- `--device`, `-d`: Inference device (`auto`, `cuda`, or `cpu`, default: `auto`)

You can also generate a fresh synthetic test video or inspect raw per-frame pose/classifier diagnostics:
```bash
python -m core.generate_demo_video
python debug_video.py
```

---

## Demonstration Workflow

1. **Run Video Analysis:** Execute `python run_video.py --input input/inout1.mp4 --output output/out.mp4`.
2. **Observe Telemetry & Touch Detection:**
   - Tracked persons receive bounding boxes with color-coded skeletons (magenta torso, blue arms, orange legs, green head, yellow fingertip dots) and a Magenta status banner (`Normal` or `Suspicious`).
   - Detected non-ignored objects appear with cyan boxes; any object touched by a hand or another object is highlighted in orange with corner brackets, a `TOUCHED: <OBJECT>` badge, yellow contact links, and a top-left `TOUCHED:` status pill.
3. **Concealment Alerts & Evidence:** When a touched or moved object stabilizes against the body (`near_body_stable`) or disappears inside the body/bag (`hidden`), the person box turns red with a `[HIDDEN: <OBJECT>]` subtitle tag, an annotated JPEG snapshot is saved in `storage/snapshots/`, and the incident is logged in `storage/visshop.db` (`status = pending_review`).

---

## Project Structure

```
project/
│
├── run_video.py                    # Main CLI & PyCharm video processing entrypoint
├── debug_video.py                  # Frame-by-frame pose & kinematic diagnostic script
├── requirements.txt                # System dependencies
├── README.md                       # Complete system documentation
├── AUDIT.md                        # Phase 0 architectural & MLOps audit
├── PLAN.md                         # Phased production upgrade roadmap
├── speech.md                       # French oral presentation script (10 slides)
├── .env.example                    # Sample environment variables
├── .gitignore                      # Git ignore rules
│
├── config/
│   ├── settings.yaml               # System, YOLO, touch, tracking, pose, filter & storage config
│   ├── thresholds.yaml             # Behavior thresholds & object_concealment criteria
│   └── camera_config.yaml          # Multi-camera & file stream definitions
│
├── core/
│   ├── __init__.py
│   ├── video_capture.py            # Stage 1: Capture, reconnection & source_fps detection
│   ├── yolo_detector.py            # Stage 2: YOLOv11n/v8n 80-class detector
│   ├── deepsort_tracker.py         # Stage 3: DeepSORT multi-person tracker
│   ├── pose_estimator.py           # Stage 4: MediaPipe Pose on per-person ROI crops
│   ├── object_touch_detector.py    # Stage 5a: Hand-object & object-object touch detection
│   ├── concealment_tracker.py      # Stage 5b: Object memory, near-body & hidden tracking
│   ├── action_classifier.py        # Stage 5c: Scale-invariant kinematic & fusion classifier
│   ├── false_alert_filter.py       # Stage 6a: 4-level anti-false-positive filter
│   ├── alert_manager.py            # Stage 6b: Sticky alert lifecycle, snapshots & DB logging
│   ├── overlay.py                  # Stage 6c: Surveillance HUD, skeleton & touch renderer
│   ├── pipeline.py                 # Unified 6-stage pipeline with FPS adaptation
│   └── generate_demo_video.py      # Synthetic retail demonstration video generator
│
├── database/
│   ├── database.py                 # Thread-safe SQLite manager & retention cleanup
│   ├── models.py                   # CameraModel, EventModel, SnapshotModel dataclasses
│   └── schema.sql                  # Relational SQLite schema (5 tables + indexes)
│
├── input/                          # Sample input test clips (.mp4 / .mov)
├── output/                         # Annotated output videos
│
├── storage/
│   ├── snapshots/                  # Stored incident JPEG snapshots
│   ├── visshop.db                  # SQLite incident & audit database
│   └── synthetic_demo.mp4          # Generated synthetic retail test video
│
├── models/
│   ├── yolo11n.pt                  # YOLOv11n pre-trained COCO weights
│   ├── yolov8n.pt                  # YOLOv8n fallback COCO weights
│   └── README.md                   # Model descriptions & provenance
│
├── tests/
│   ├── test_alert_filter.py        # 4-level false alert filter tests
│   ├── test_classifier.py          # Kinematic classifier, pose-only cap & FPS scaling tests
│   ├── test_concealment_tracker.py # Hidden, near-body, stationary & sticky alert tests
│   ├── test_database.py            # SQLite CRUD & statistics tests
│   ├── test_detector.py            # YOLO detector tests
│   ├── test_fps_adaptation.py      # 15/60 FPS automatic threshold scaling tests
│   ├── test_object_touch.py        # Hand-object & object-object touch geometry tests
│   ├── test_pipeline_e2e.py        # End-to-end 6-stage pipeline integration test
│   ├── test_pose.py                # Per-person ROI crop & adaptive skip tests
│   └── test_tracker.py             # DeepSORT tracker lifecycle tests
│
└── docs/
    ├── architecture.md             # Technical architecture & module specification
    ├── pipeline.md                 # Vision pipeline, touch & concealment algorithms
    ├── database.md                 # Schema specification & retention rules
    ├── evaluation.md               # Metrics, dataset schema & ML roadmap
    └── presentation.html           # Interactive 10-slide HTML presentation (FR)
```

---

## Documentation & Roadmap

- [Architecture Specification](docs/architecture.md) — System layers, module responsibilities, and hardware acceleration.
- [Vision Pipeline & Algorithms](docs/pipeline.md) — Detailed 6-stage math, touch detection, concealment tracking, and FPS adaptation.
- [Database Schema & Governance](docs/database.md) — Relational tables, indexes, and 30-day retention policy.
- [Evaluation Framework](docs/evaluation.md) — Target benchmarks, annotation schema, and ML roadmap.
- [Interactive Presentation](docs/presentation.html) & [Oral Script](speech.md) — 10-slide technical presentation in French.
- [System Audit](AUDIT.md) & [Production Plan](PLAN.md) — Phase 0 gap analysis and planned upgrades (ByteTrack, XGBoost/GRU/ST-GCN, FastAPI, React dashboard, Docker).

---

## Ethical Deployment & Privacy Compliance

VisShop AI adheres to strict data privacy principles:
- **No Facial Recognition:** No face embeddings or biometric identity matching systems are included.
- **Configurable Retention:** Automated periodic cleanup purges event records and snapshots older than 30 days (`storage.retention_days` via `DatabaseManager.cleanup_old_data()`).
- **Audit Trails:** Every operator review decision and note is immutably logged in `alert_status_history`.
- **Human in the Loop:** System outputs are strictly decision-support alerts (`pending_review`) for qualified human security personnel.

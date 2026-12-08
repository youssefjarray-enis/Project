# VisShop AI — Professional Computer Vision Surveillance Assistant

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/YOLO-v11n%20%7C%20v8n-red.svg)](https://docs.ultralytics.com/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-green.svg)](https://developers.google.com/mediapipe)
[![DeepSORT](https://img.shields.io/badge/Tracking-DeepSORT-orange.svg)](https://github.com/levan92/deep_sort_realtime)

VisShop AI is a complete, modular, real-time computer vision system engineered for retail surveillance assistance. It monitors multi-camera video streams, tracks individuals across scenes, extracts 3D skeleton and hand kinematics, and flags potentially suspicious concealment behaviors for human security verification.

> **Responsible AI Notice:** VisShop AI flags behavioral anomalies for review. It does not declare guilt, infer theft, or employ facial recognition. Every alert represents a potential incident requiring human confirmation.

---

## Key Features

- **Six-Stage Core Pipeline:**
  1. **Video Ingestion:** Multi-source (USB Webcams with DSHOW, RTSP streams, IP cameras, offline video) with automatic reconnection.
  2. **YOLO Detection:** YOLOv11n primary detector with automatic fallback to YOLOv8n.
  3. **Multi-Person Tracking:** DeepSORT with MobileNet embeddings to handle occlusions and maintain spatial trajectories.
  4. **Holistic Pose Analysis:** MediaPipe Holistic extracted on per-person ROI crops in static image mode with adaptive frame skipping.
  5. **Kinematic Behavior & Object Touch Engine:** Transparent spatial-temporal scoring across 4 target concealment behaviors plus real-time **Object Touch Detection** (hand/person-to-object and object-to-object contact).
  6. **Four-Level False Alert Filter & Overlay:** Level 1 Contextual Dwell, Level 2 Weighted Moving Average, Level 3 Hysteresis, Level 4 Cooldown suppression, and visual overlay highlighting touched objects.
- **Target Behaviors & Default Thresholds:**
  - **Pocket Concealment:** Hand-to-hip dwell & insertion (Threshold: `0.72`)
  - **Under-Clothing Concealment:** Hand-to-torso dwell & inward reach (Threshold: `0.78`)
  - **Backpack Concealment:** Hand reaches behind shoulder/neck (Threshold: `0.70`)
  - **Handbag Concealment:** Repeated lateral flank/bag manipulation (Threshold: `0.75`)
- **Object Touch Detection:** Detects when a person's hand touches an object (e.g. bottle, cell phone, book, bag) or when two objects touch each other, highlighting the touched object and contact link on the video output.
- **Persistence & Audit:** Thread-safe SQLite database storing incident histories, operator review notes, and snapshot evidence.

---

## System Architecture

```
                                  [Video Source]
                         (USB Webcam / RTSP / Video File)
                                        │
                                        ▼
                   ┌───────────────────────────────────────────┐
                   │        Stage 1: Video Capture Stream      │
                   └─────────────────────┬─────────────────────┘
                                         ▼
                   ┌───────────────────────────────────────────┐
                   │      Stage 2: YOLOv11n Person Detector    │
                   └─────────────────────┬─────────────────────┘
                                         ▼
                   ┌───────────────────────────────────────────┐
                   │    Stage 3: DeepSORT Multi-Person Tracker │
                   └─────────────────────┬─────────────────────┘
                                         ▼
                   ┌───────────────────────────────────────────┐
                   │   Stage 4: MediaPipe Holistic ROI Pose    │
                   └─────────────────────┬─────────────────────┘
                                         ▼
                   ┌───────────────────────────────────────────┐
                   │  Stage 5: Kinematic Action Classifier     │
                   └─────────────────────┬─────────────────────┘
                                         ▼
                   ┌───────────────────────────────────────────┐
                   │ Stage 6: 4-Level False-Positive Filter    │
                   │  (Dwell -> Smoothing -> Hysteresis -> CD) │
                   └─────────────────────┬─────────────────────┘
                                         │
                    ┌────────────────────┴────────────────────┐
                    ▼                                         ▼
         ┌─────────────────────┐                   ┌─────────────────────┐
         │ Red Alert Overlay   │                   │ SQLite Persistence  │
         │ & Live Video Feed   │                   │ & Snapshot Evidence │
         └─────────────────────┘                   └─────────────────────┘
```

---

## Installation & Quickstart

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12 (64-bit)
- Windows 10/11 or Linux
- Optional: NVIDIA GPU with CUDA for accelerated inference (CPU execution is fully supported)

### 2. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 3. Run Automated Test Suite
```bash
python -m pytest tests/
```
All unit tests and end-to-end integration tests validate detection, tracking, kinematic classification, false-positive filtering, and database operations.

### 4. Run Video Processing Pipeline
```bash
python run_video.py --input sac.mp4 --output output_sac.mp4 --show
```
Use `--no-show` for headless processing without an OpenCV preview window.

---

## Demonstration Workflow

1. **Run Video Analysis:** Execute `python run_video.py --input sac.mp4 --output output_sac.mp4`.
2. **Observe Telemetry & Touch Detection:**
   - Tracked persons receive bounding boxes with skeletons and status banners (`Normal` / `Suspicious`).
   - Detected objects appear with cyan boxes; any object touched by a hand or another object is highlighted in orange with a `TOUCHED: <OBJECT>` badge and yellow contact link.
3. **Concealment Alerts:** When sustained concealment behavior is detected, a red bounding box highlights the person, an incident snapshot is saved in `storage/snapshots/`, and the event is logged in `storage/visshop.db`.

---

## Project Structure

```
VisShopAI/
│
├── run_video.py                # Main video processing entrypoint
├── requirements.txt            # System dependencies
├── README.md                   # Complete system documentation
├── .env.example                # Sample environment variables
├── .gitignore                  # Git ignore rules
│
├── config/
│   ├── settings.yaml           # Core system and model parameters
│   ├── thresholds.yaml         # Configurable concealment thresholds
│   └── camera_config.yaml      # Multi-camera stream definitions
│
├── core/
│   ├── video_capture.py        # Stage 1: Capture & auto-reconnection
│   ├── yolo_detector.py        # Stage 2: YOLOv11n/v8n object & person detector
│   ├── deepsort_tracker.py     # Stage 3: DeepSORT multi-person tracker
│   ├── pose_estimator.py       # Stage 4: MediaPipe Pose & hand keypoints
│   ├── action_classifier.py    # Stage 5a: Modular kinematic behavior engine
│   ├── object_touch_detector.py# Stage 5b: Hand-object & object-object touch detection
│   ├── false_alert_filter.py   # Stage 6a: 4-level anti-false-positive filter
│   ├── alert_manager.py        # Stage 6b: Incident lifecycle & snapshots
│   ├── overlay.py              # Stage 6c: Surveillance & touched-object HUD overlay
│   ├── pipeline.py             # Unified end-to-end processing pipeline
│   └── generate_demo_video.py  # Synthetic test video generator
│
├── database/
│   ├── database.py             # Thread-safe SQLite manager & migrations
│   ├── models.py               # Data models for cameras, events, snapshots
│   └── schema.sql              # Relational SQL schema
│
├── storage/
│   ├── snapshots/              # Stored incident JPEG images
│   ├── logs/                   # Structured JSON audit logs
│   ├── exports/                # Exported CSV/PDF analytics reports
│   └── synthetic_demo.mp4      # Generated retail demonstration video
│
├── models/
│   ├── yolo11n.pt              # YOLOv11n pre-trained weights
│   ├── yolov8n.pt              # YOLOv8n fallback weights
│   └── README.md               # Model descriptions & provenance
│
├── tests/
│   ├── test_detector.py        # YOLO detector tests
│   ├── test_tracker.py         # DeepSORT tracker tests
│   ├── test_classifier.py      # Kinematic behavior tests
│   ├── test_alert_filter.py    # 4-level false alert filter tests
│   ├── test_database.py        # SQLite CRUD & statistics tests
│   └── test_pipeline_e2e.py    # End-to-end pipeline integration test
│
└── docs/
    ├── architecture.md         # Technical architecture specification
    ├── pipeline.md             # Vision pipeline & kinematic algorithms
    ├── database.md             # Schema specification & retention rules
    └── evaluation.md           # Metrics, dataset schema & ML roadmap
```

---

## Ethical Deployment & Privacy Compliance

VisShop AI adheres to strict data privacy principles:
- **No Facial Recognition:** No face embeddings or identity matching systems are included.
- **Configurable Retention:** Automated periodic cleanup purges snapshots after 30 days (configurable).
- **Audit Trails:** Every review decision and note is immutably logged in `alert_status_history`.
- **Human in the Loop:** System outputs are strictly decision-support alerts for qualified human security personnel.

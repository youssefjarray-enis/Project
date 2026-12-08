# VisShop AI — Professional Computer Vision Surveillance Assistant

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/)
[![YOLOv11](https://img.shields.io/badge/YOLO-v11n%20%7C%20v8n-red.svg)](https://docs.ultralytics.com/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Holistic-green.svg)](https://developers.google.com/mediapipe)
[![DeepSORT](https://img.shields.io/badge/Tracking-DeepSORT-orange.svg)](https://github.com/levan92/deep_sort_realtime)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)

VisShop AI is a complete, modular, real-time computer vision system engineered for retail surveillance assistance. It monitors multi-camera video streams, tracks individuals across scenes, extracts 3D skeleton and hand kinematics, and flags potentially suspicious concealment behaviors for human security verification.

> **Responsible AI Notice:** VisShop AI flags behavioral anomalies for review. It does not declare guilt, infer theft, or employ facial recognition. Every alert represents a potential incident requiring human confirmation.

---

## Key Features

- **Six-Stage Core Pipeline:**
  1. **Video Ingestion:** Multi-source (USB Webcams with DSHOW, RTSP streams, IP cameras, offline video) with automatic reconnection.
  2. **YOLO Detection:** YOLOv11n primary detector with automatic fallback to YOLOv8n.
  3. **Multi-Person Tracking:** DeepSORT with MobileNet embeddings to handle occlusions and maintain spatial trajectories.
  4. **Holistic Pose Analysis:** MediaPipe Holistic extracted on per-person ROI crops in static image mode with adaptive frame skipping.
  5. **Kinematic Behavior Engine:** Transparent spatial-temporal scoring across 4 target concealment behaviors.
  6. **Four-Level False Alert Filter & Overlay:** Level 1 Contextual Dwell, Level 2 Weighted Moving Average, Level 3 Hysteresis, and Level 4 Cooldown suppression.
- **Target Behaviors & Default Thresholds:**
  - **Pocket Concealment:** Hand-to-hip dwell & insertion (Threshold: `0.72`)
  - **Under-Clothing Concealment:** Hand-to-torso dwell & inward reach (Threshold: `0.78`)
  - **Backpack Concealment:** Hand reaches behind shoulder/neck (Threshold: `0.70`)
  - **Handbag Concealment:** Repeated lateral flank/bag manipulation (Threshold: `0.75`)
- **Professional Dashboard:** Streamlit UI in high-end dark theme (`Overview`, `Live Monitoring`, `Incident Center`, `Analytics`, `Camera Management`, `System Settings`).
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

### 4. Launch the Surveillance Dashboard
```bash
python -m streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## Demonstration Workflow

1. **Start Monitoring:** Navigate to **Live Monitoring** in the sidebar.
2. **Select Feed:** Choose `Default USB Webcam (0)` or the built-in `Synthetic Aisle Feed` (`storage/synthetic_demo.mp4`).
3. **Click Start Feed:** The AI pipeline initializes YOLOv11n, DeepSORT, and MediaPipe Holistic.
4. **Observe Telemetry:** Tracked persons receive ice-blue bracketed bounding boxes with Track IDs.
5. **Simulate Concealment:** When a person reaches into their pocket or beneath clothing for sustained frames, the 4-level filter engages:
   - A **Red Blinking Bounding Box** highlights the person.
   - An incident snapshot is captured and stored in `storage/snapshots/`.
   - The event appears in the live incident ticker and the database.
6. **Incident Management:** Navigate to **Alert Center** to review the high-resolution snapshot, inspect confidence metrics, and transition the status (`Acknowledge`, `Verify Suspicious`, or `Dismiss as False Alarm`).
7. **Analyze Metrics:** Open **Analytics** to view temporal distribution, behavior breakdowns, and operator verification rates.

---

## Project Structure

```
VisShopAI/
│
├── app.py                      # Main Streamlit dashboard application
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
│   ├── yolo_detector.py        # Stage 2: YOLOv11n/v8n person detector
│   ├── deepsort_tracker.py     # Stage 3: DeepSORT multi-person tracker
│   ├── pose_estimator.py       # Stage 4: MediaPipe Holistic on ROIs
│   ├── action_classifier.py    # Stage 5: Modular kinematic behavior engine
│   ├── false_alert_filter.py   # Stage 6a: 4-level anti-false-positive filter
│   ├── alert_manager.py        # Stage 6b: Incident lifecycle & snapshots
│   ├── overlay.py              # Stage 6c: Red blinking alert HUD overlay
│   ├── pipeline.py             # Unified end-to-end processing pipeline
│   └── generate_demo_video.py  # Synthetic test video generator
│
├── dashboard/
│   ├── overview.py             # Page 1: High-level operations summary
│   ├── live_monitoring.py      # Page 2: Real-time surveillance room
│   ├── alerts.py               # Page 3: Incident review & audit center
│   ├── analytics.py            # Page 4: Statistical charts & metrics
│   ├── cameras.py              # Page 5: Camera device configuration
│   ├── settings.py             # Page 6: System & threshold controls
│   └── components/
│       └── metrics_cards.py    # Reusable dark-themed UI components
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

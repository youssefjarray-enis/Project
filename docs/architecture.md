# VisShop AI — System Architecture Specification

## 1. System Mission & Scope
VisShop AI is an intelligent retail surveillance assistance system engineered to analyze live multi-camera video streams and detect potentially suspicious concealment behaviors in real time.

> **Responsible Deployment Notice:** VisShop AI is designed strictly as a security-assistance tool. It does not determine guilt or accuse individuals of theft. All alerts represent flagged behavioral anomalies presented to trained security operators for manual verification.

---

## 2. High-Level Modular Architecture

```
+-----------------------------------------------------------------------------------+
|                               VisShop AI Application                             |
+-----------------------------------------------------------------------------------+
                                          |
                +-------------------------+-------------------------+
                |                                                   |
      [Core Vision Pipeline]                              [Web Interface & API]
                |                                                   |
   Stage 1: Video Capture Stream                         Streamlit Dashboard
   Stage 2: YOLO Person Detector                               - Page 1: Overview
   Stage 3: DeepSORT Multi-Person Tracker                      - Page 2: Live Monitoring
   Stage 4: MediaPipe Holistic ROI Pose                        - Page 3: Incident Center
   Stage 5: Kinematic Behavior Classifier                      - Page 4: Analytics
   Stage 6: 4-Level Anti-False-Positive Filter                 - Page 5: Cameras
            & Alert Management / Overlay                       - Page 6: Settings
                |                                                   |
                +-------------------------+-------------------------+
                                          |
                         +---------------------------------+
                         |   Persistence & Storage Layer   |
                         |  - SQLite (WAL Mode, Threaded)  |
                         |  - JPEG Incident Snapshots      |
                         |  - Structured YAML Configs      |
                         +---------------------------------+
```

---

## 3. Hardware Architecture & Acceleration
- **Perception Inference:** YOLOv11n (or YOLOv8n fallback) runs on PyTorch with automatic hardware sensing (`cuda` vs `cpu`).
- **DeepSORT Embedder:** Utilizes MobileNet feature extractor for cosine distance identity association across frame occlusions.
- **Pose Extraction:** Google MediaPipe Holistic operates on person Region of Interest (ROI) crops in static image mode with adaptive frame skipping (1 out of every 2 frames on CPU, every frame on GPU).
- **Concurrency & Thread-Safety:** Database interactions use SQLite with threading locks and write-ahead logging (WAL), preventing database locks during live video streaming.

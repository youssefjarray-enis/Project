# VisShop AI — Evaluation Framework & Dataset Strategy

## 1. Metric Targets vs. Empirical Measurement

Target benchmarks for production retail surveillance (as defined for system evaluation):
- **Precision:** $\ge 92\%$
- **Recall:** $\ge 87\%$
- **$F_1$-Score:** $\ge 0.89$
- **False-Positive Rate:** $< 2.0$ false alarms per hour of active surveillance
- **Alert Latency:** $< 2.5$ seconds from initial interaction onset to screen alert

> **Empirical Integrity Rule:** In accordance with computer vision research standards, heuristic/rule-based scores must not be represented as trained ML metrics. True Precision, Recall, $F_1$, PR-AUC, and ROC-AUC must be measured exclusively against labeled ground-truth video benchmarks using strict video/scene-level train/val/test splits (never frame-level random shuffling).

---

## 2. Current Verification Coverage (`tests/`)

The current codebase is verified by **34 automated `pytest` tests** across 10 test modules:
- `tests/test_detector.py` — YOLO model loading, blank-frame inference, and DeepSORT formatting
- `tests/test_tracker.py` — DeepSORT track initialization and trajectory lifecycle
- `tests/test_pose.py` — Per-person ROI crop coordinate mapping and per-track adaptive frame skipping
- `tests/test_object_touch.py` — Point/box geometry, hand-object touch, object-object touch, duplicate IoU filtering, and overlay rendering
- `tests/test_concealment_tracker.py` — Hidden item detection, backpack concealment, flicker immunity, `near_body_stable` rule, stationary-object immunity, and `sticky_suspicious` latching
- `tests/test_classifier.py` — Scale-invariant torso normalization, `thresholds.yaml` wiring, `pose_only_max_score` cap, and FPS dwell scaling
- `tests/test_alert_filter.py` — Minimum observation gating, WMA smoothing, hysteresis, and cooldown suppression
- `tests/test_fps_adaptation.py` — `source_fps` probing and automatic 15/60 FPS threshold scaling
- `tests/test_database.py` — SQLite camera CRUD, event logging, audit history, and statistics
- `tests/test_pipeline_e2e.py` — End-to-end 6-stage pipeline execution on `storage/synthetic_demo.mp4`

---

## 3. Benchmark Dataset Format Specification

To train and evaluate supervised temporal models, annotated datasets should follow this JSON schema:

```json
{
  "dataset_version": "1.0",
  "annotations": [
    {
      "annotation_id": "ANN-00124",
      "video_id": "store_cctv_aisle3_20261103_0800.mp4",
      "person_track_id": 4,
      "behavior_label": "pocket_concealment",
      "start_time_sec": 14.20,
      "end_time_sec": 17.65,
      "camera_metadata": {
        "camera_id": "cam_aisle_3",
        "angle": "overhead_45deg",
        "lighting": "standard_retail_fluorescent",
        "occlusion_level": "moderate"
      },
      "verified_ground_truth": true
    }
  ]
}
```

---

## 4. Supervised Machine Learning Roadmap
When labeled spatial-temporal sequences become available (see also [PLAN.md](../PLAN.md)):
1. **Feature Input Vector:** Rolling temporal windows of MediaPipe pose/hand landmarks, hand velocity/acceleration, object-touch/disappearance signals from `ObjectConcealmentTracker`, and person-normalized distances.
2. **Model Architecture:** Tabular baselines (XGBoost / Random Forest with SHAP) and temporal sequence models (GRU / LSTM, ST-GCN, or ActionFormer) with calibrated probability fusion.
3. **Pluggable Integration:** Subclass `BaseBehaviorClassifier` in `core/action_classifier.py` without modifying upstream perception or downstream filtering/alert stages.

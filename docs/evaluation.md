# VisShop AI — Evaluation Framework & Dataset Strategy

## 1. Metric Targets vs. Empirical Measurement

The challenge specifies the following target benchmarks for production surveillance:
- **Precision:** $\ge 92\%$
- **Recall:** $\ge 87\%$
- **$F_1$-Score:** $\ge 0.89$
- **False-Positive Rate:** $< 2.0$ false alarms per hour of active surveillance
- **Alert Latency:** $< 2.5$ seconds from initial interaction onset to screen alert

> **Empirical Integrity Rule:** In accordance with computer vision research standards, baseline kinematic heuristic scores must not be represented as trained ML results. True Precision, Recall, and F1 metrics are evaluated exclusively against labeled ground-truth video benchmarks.

---

## 2. Benchmark Dataset Format Specification

To train and evaluate supervised temporal models, annotated datasets must follow this JSON schema:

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

## 3. Supervised Machine Learning Roadmap
When labeled spatial-temporal sequences become available:
1. **Feature Input Vector:** 30-frame window $\times$ 33 MediaPipe 3D joint coordinates + 42 2D hand landmarks normalized by body height.
2. **Model Architecture:** Spatio-Temporal Graph Convolutional Networks (ST-GCN) or Temporal Action Detection Transformers (ActionFormer).
3. **Pluggable Integration:** Replace `KinematicRuleBehaviorClassifier` with `MLBehaviorClassifier` by subclassing `BaseBehaviorClassifier` in `core/action_classifier.py` without modifying downstream pipeline stages.

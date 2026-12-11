# VisShop AI — Vision Pipeline & Behavioral Inference

This document specifies the 6-stage computer vision pipeline implemented in `core/pipeline.py` (`SurveillancePipeline`) and its default configuration in `config/settings.yaml` and `config/thresholds.yaml`.

---

## Automatic FPS Adaptation (`core/pipeline.py`)

All frame-count thresholds in `config/settings.yaml` and `config/thresholds.yaml` are calibrated for `reference_fps: 30.0`. When `system.auto_scale_thresholds_by_fps: true`:

$$\text{fps\_scale} = \text{clamp}\left(\frac{\text{source\_fps}}{30.0},\ 0.25,\ 4.0\right)$$

Frame-count parameters are scaled via `max(min_frames, round(base_frames * fps_scale))` across:
- **Tracking:** `max_age` (`30`, min `5`), `n_init` (`2`, min `1`)
- **Pose:** `eval_window_frames` (`15`, min `4`), `history_length` (`30`, min `6`)
- **Object Touch & Concealment:** `object_touch.min_touch_frames` (`1`), `object_concealment.min_touch_frames` (`2`), `disappear_confirm_frames` (`4`), `max_touch_gap_frames` (`45`), `concealment_hold_frames` (`15`), `max_object_memory_frames` (`90`), `near_body_stable_frames` (`8`)
- **Classifier & Filter:** `min_dwell_frames` (`4`), `sliding_window_size` (`15`), `min_interaction_frames` (`3`)

For example, on a **60 FPS** video (`2.0x`), `disappear_confirm_frames` scales from `4` to `8` and `near_body_stable_frames` from `8` to `16`; on a **15 FPS** video (`0.5x`), they halve to `2` and `4`.

---

## The Six Processing Stages

### Stage 1: Video Capture (`core/video_capture.py`)
- Ingests USB webcams (`cv2.CAP_DSHOW` on Windows), RTSP streams, HTTP IP cameras, and local video files (`.mp4`, `.mov`, etc.).
- Automatically probes native `source_fps` (`CAP_PROP_FPS` within `[1.0, 240.0]`, fallback to `target_fps`).
- Preserves native resolution and aspect ratio for offline video files (`target_resolution=None`), while normalizing live streams to `1280x720`.
- Reconnection supervisor retries dropped live streams every `reconnect_interval_sec` (`3.0s` default); `run_video.py` disables file looping (`is_file_source = False`) for batch processing.

### Stage 2: Person, Bag & Item Detection (`core/yolo_detector.py`)
- Uses **YOLOv11n** (`models/yolo11n.pt`) as primary detector with automatic fallback to **YOLOv8n** (`models/yolov8n.pt`).
- Runs with `target_classes: "all"` (all 80 COCO classes), `confidence_threshold: 0.30`, and `iou_threshold: 0.45`.
- Separates detections into:
  - **Persons** (`class_id == 0`, forwarded to DeepSORT)
  - **Bags** (`BAG_CLASSES = {"backpack", "handbag", "suitcase"}`)
  - **Retail items** (all other detected classes excluding `ignored_object_classes` such as `chair`, `couch`, `dining table`, `tv`, `refrigerator`, vehicles, and traffic furniture).

### Stage 3: Multi-Person Tracking (`core/deepsort_tracker.py`)
- Wraps `deep-sort-realtime` with MobileNet appearance embeddings (`max_cosine_distance: 0.3`, `nn_budget: 100`, `n_init: 2`, `max_age: 30` at 30 FPS).
- Assigns persistent, non-biometric `track_id` values and maintains per-track `PersonTrack` trajectory and bounding box histories (up to `60` frames).

### Stage 4: Per-Person ROI Pose Analysis (`core/pose_estimator.py`)
- Computes a padded Region of Interest around each tracked person (`use_roi_crop: true`, `roi_padding: 0.15`).
- Executes **MediaPipe Pose** (`mp.solutions.pose.Pose`) in `static_image_mode=True` (`model_complexity: 1`, `min_detection_confidence: 0.30`, `min_tracking_confidence: 0.30`) on each crop independently so nearby individuals do not corrupt each other's pose state.
- Extracts 17 keypoints (`KEYPOINT_INDICES`): `nose`, shoulders, elbows, wrists, pinkies, indices, thumbs, hips, and knees, mapped back to both global normalized coordinates `(x, y)`, global pixels `(px, py)`, and ROI-relative `(roi_x, roi_y)`.
- **Occlusion Fallback:** If `left_hip` or `right_hip` is missing or has visibility `< 0.4`, estimates hip position proportionally downward from the visible shoulder (`est_torso = clamp(max(shoulder_span * 1.5, 0.35 * crop_h / frame_h), 0.08, 0.45)`).
- Supports optional per-track `adaptive_frame_skipping` (disabled by default: `false`, interval `1`).

### Stage 5: Object Touch, Concealment & Behavior Classification

#### Stage 5a: Object Touch Detection (`core/object_touch_detector.py`)
- **Hand <-> Object:** Extracts visible left/right hand landmarks (`index`, `thumb`, `pinky`, `wrist` with visibility $\ge 0.25$) plus an estimated palm center extending $0.22 \times (\text{wrist} - \text{elbow})$ along the forearm. Flags contact when point-to-box distance is within:
  $$\text{effective\_hand\_margin} = \max(35.0\text{ px},\ 0.04 \times \text{frame\_diag})$$
- **Object <-> Object:** Computes edge-to-edge box distance and flags contact within `15.0 px` (`object_touch_margin_px`), while ignoring duplicate YOLO labels on the same physical object when $\text{IoU} \ge 0.70$ (`same_object_iou_threshold`).
- **Temporal Confirmation:** Requires `min_touch_frames` consecutive frames (default `1`) before emitting confirmed touch events.

#### Stage 5b: Object Concealment Tracker (`core/concealment_tracker.py`)
Maintains persistent `TrackedObject` IDs (including initial scene bounding box `initial_box`) and `TouchedItemMemory` per `(track_id, object_id)` pair:
1. **Rule 1 — `near_body_stable` (`near_body_boost_score: 0.85`):**
   - Triggers when an item has displaced significantly from `initial_box` ($\text{disp} \ge \max(25.0\text{ px},\ 0.45 \times \text{diag})$ and $\text{IoU} < 0.60$), did not simply originate inside the person's torso without being touched, is near `_person_body_core` or a carried bag, and remains stable in person-relative coordinates (`near_body_stability_tol: 0.15`) for at least `near_body_stable_frames` (`8` at 30 FPS).
2. **Rule 2 — `hidden` (`concealment_boost_score: 0.90`):**
   - Triggers when a touched/body-proximate object (`min_touch_frames: 2`) disappears for at least `disappear_confirm_frames` (`4` at 30 FPS) within `max_touch_gap_frames` (`45`), provided its last position was not near the frame border (`12.0 px` margin) and overlapped the person box or a bag (`in_person`, `in_bag`, or `was_overlapping_person`).
   - Infers the target behavior category (`backpack_score`, `pocket_score`, or `clothing_score`) from bag overlap, pose shoulder/hip vertical bounds, or fallback bounding-box height ratio.
3. **Rule 3 — `sticky_suspicious` (`true`):**
   - Once a tracked person triggers either criterion, their suspicion state stays latched for the lifetime of the track until `cleanup_old_tracks()` prunes them upon leaving the scene.

#### Stage 5c: Kinematic Behavior Classifier (`core/action_classifier.py`)
Computes three behavioral confidence scores ($0.0 \le S \le 1.0$) over the recent pose evaluation window (`eval_window_frames: 15` at 30 FPS):
- Distances are normalized by torso height relative to `REFERENCE_TORSO_HEIGHT = 0.35` so thresholds remain scale-invariant across camera distances:
  1. **Pocket Concealment (`pocket_score`, threshold `0.65`):** Wrist-to-hip normalized distance `< 0.22` (`proximity_hip_threshold`) near or below hip level, sustained for `min_dwell_frames: 4`.
  2. **Under-Clothing Concealment (`clothing_score`, threshold `0.65`):** Wrist-to-torso-center normalized distance `< 0.22` (`proximity_torso_threshold`) between shoulder and hip bounds, sustained for `min_dwell_frames: 4`.
  3. **Backpack Concealment (`backpack_score`, threshold `0.68`):** Wrist-to-shoulder normalized distance `< 0.25` (`proximity_shoulder_threshold`) or direct wrist-inside-backpack box overlap, sustained for `min_dwell_frames: 4`.
- **Pose + Object Fusion:** If `touch_context` contains concealment boosts, scores are boosted to `max(kinematic_score, boost)`. If a person has **no** active/recent object touch and **no** bag interaction, pose-only scores are capped at `pose_only_max_score: 0.55` (below the `0.60` filter activation and `0.65`/`0.68` behavior thresholds) to prevent false positives on ordinary posture.

### Stage 6: Four-Level Anti-False-Positive Filter, Alerts & Overlay

#### False Alert Filter (`core/false_alert_filter.py`)
1. **Level 1 (Minimum Observations):** Requires at least `min_interaction_frames: 3` observations in the window before activation.
2. **Level 2 (Temporal Smoothing):** Linearly Weighted Moving Average (WMA, weights $1 \dots N$) over a `sliding_window_size: 15` frame buffer.
3. **Level 3 (Hysteresis & Sticky Latch):** Activates when smoothed score $\ge 0.60$ (`hysteresis_activation`). When `sticky_active: true` (`filter.sticky_suspicious: true`), stays active for the track; otherwise deactivates only below `0.35` (`hysteresis_deactivation`).
4. **Level 4 (Cooldown Anti-Spam):** Throttles duplicate database/snapshot alert generation per `(track_id, behavior_category)` using `cooldown_seconds: 3.0`.

#### Alert Manager (`core/alert_manager.py`) & Overlay (`core/overlay.py`)
- When `trigger_alert` is `True` and `smoothed_score` meets the behavior threshold (`0.65` / `0.68`), `AlertManager` saves an annotated JPEG snapshot to `storage/snapshots/` and inserts a `pending_review` event into SQLite (`storage/visshop.db`), noting any concealed object classes.
- `VideoOverlayRenderer` draws color-coded skeletons, cyan object boxes, orange highlighted boxes with corner brackets and `TOUCHED: <OBJECT>` badges, yellow contact lines, green (`Normal`) or red (`Suspicious`) person boxes with Magenta status banners and `[HIDDEN: <OBJECT>]` tags, plus a top-right `LIVE | FPS` badge and top-left `TOUCHED:` pill.

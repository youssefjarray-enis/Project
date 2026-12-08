"""Diagnostic script to inspect detection, pose landmarks and scores on sac.mp4."""
import cv2
import yaml
import numpy as np
from core.yolo_detector import YOLOPersonDetector
from core.deepsort_tracker import MultiPersonTracker
from core.pose_estimator import PoseEstimator
from core.action_classifier import KinematicRuleBehaviorClassifier
from core.false_alert_filter import FalseAlertFilter

def diagnose(video_path="sac.mp4"):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Cannot open", video_path)
        return

    detector = YOLOPersonDetector(device_mode="cpu", confidence_threshold=0.35)
    tracker = MultiPersonTracker(max_age=30, n_init=1) # n_init=1 so track confirms immediately!
    pose_estimator = PoseEstimator(adaptive_frame_skipping=False) # process every frame for debugging
    classifier = KinematicRuleBehaviorClassifier()
    filter_ = FalseAlertFilter(min_interaction_frames=3, activation_threshold=0.50)

    frame_idx = 0
    max_scores = {"pocket": 0.0, "clothing": 0.0, "backpack": 0.0, "handbag": 0.0}
    pose_detected_count = 0
    persons_detected_count = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frame_idx += 1

        # Resize to standard
        frame = cv2.resize(frame, (1280, 720))

        dets = detector.detect(frame)
        formatted = detector.format_for_deepsort(dets)
        tracks = tracker.update(formatted, frame)

        if tracks:
            persons_detected_count += 1

        for track in tracks:
            tid = track["track_id"]
            bbox = track["box_xyxy"]
            pose = pose_estimator.process_person(frame, tid, bbox, force_process=True)

            if pose and pose.get("has_pose"):
                pose_detected_count += 1
                history = pose_estimator.get_history(tid)
                recent = history.get_recent(15) if history else [pose]
                scores = classifier.evaluate(tid, recent)
                verdicts = filter_.process(tid, scores, current_time=float(frame_idx))

                for k, v in scores.items():
                    short_k = k.replace("_score", "")
                    if v > max_scores[short_k]:
                        max_scores[short_k] = v

                if frame_idx % 30 == 0:
                    lm = pose.get("landmarks", {})
                    rw = lm.get("right_wrist")
                    lw = lm.get("left_wrist")
                    print(f"Frame {frame_idx} | Track #{tid} | Scores: {scores} | LW:{'OK' if lw else 'MISS'} RW:{'OK' if rw else 'MISS'}")

    cap.release()
    print("-" * 60)
    print(f"Total Frames: {frame_idx}")
    print(f"Frames with Person Detected: {persons_detected_count}")
    print(f"Frames with Pose Landmarks Extracted: {pose_detected_count}")
    print(f"Peak Scores Achieved Across Video: {max_scores}")

if __name__ == "__main__":
    diagnose()

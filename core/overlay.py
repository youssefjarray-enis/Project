"""Stage 6: Professional Security Monitoring Video Overlay Engine.

Visual styling strictly aligned with real-time surveillance standards and reference specification:
- Solid Bounding Box: Green (0, 255, 0) in Normal state, Red (0, 0, 255) in Suspicious state.
- Status Banner: Filled Magenta (255, 0, 255) badge at top-left with white bold text ("Normal" / "Suspicious").
- Behavior Details: Clear alert tag showing the identified concealment behavior and confidence.
- Clean Color-Coded Pose Skeleton:
  * Head / Face: Green (0, 255, 0)
  * Arms / Shoulders: Dodger Blue (255, 140, 0 in BGR)
  * Torso: Magenta (255, 0, 255 in BGR)
  * Legs: Orange (0, 165, 255 in BGR)
"""

import cv2
import time
import numpy as np
from typing import List, Dict, Any, Optional

# Skeleton connections categorized by anatomical group
ARM_CONNECTIONS = [
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist")
]

TORSO_CONNECTIONS = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip")
]

LEG_CONNECTIONS = [
    ("left_hip", "left_knee"),
    ("right_hip", "right_knee")
]


class VideoOverlayRenderer:
    """Renders clean, professional security surveillance telemetry and skeleton overlay."""

    def __init__(self, blink_frequency_hz: float = 2.5):
        self.blink_frequency = blink_frequency_hz

        # Exact reference colors (BGR)
        self.COLOR_GREEN = (0, 255, 0)          # Normal state bounding box
        self.COLOR_RED = (0, 0, 255)            # Suspicious state bounding box
        self.COLOR_MAGENTA = (255, 0, 255)      # Reference "Normal" / "Suspicious" badge background
        self.COLOR_WHITE = (255, 255, 255)      # Text color
        self.COLOR_BLUE_ARMS = (255, 140, 0)    # Arms and shoulders (Light Blue / Dodger Blue in BGR)
        self.COLOR_ORANGE_LEGS = (0, 165, 255)  # Legs and hips (Orange in BGR)
        self.COLOR_GREEN_HEAD = (0, 255, 0)     # Head keypoints

    def draw_skeleton(self, img: np.ndarray, landmarks: Dict[str, Any]):
        """Draws clean, color-coded human skeleton keypoints and bones matching reference."""
        if not landmarks:
            return

        h, w = img.shape[:2]

        def get_pt(name: str):
            p = landmarks.get(name)
            if p:
                return (int(p["x"] * w), int(p["y"] * h))
            return None

        # 1. Torso bones (Magenta)
        for p1_name, p2_name in TORSO_CONNECTIONS:
            pt1 = get_pt(p1_name)
            pt2 = get_pt(p2_name)
            if pt1 and pt2:
                cv2.line(img, pt1, pt2, self.COLOR_MAGENTA, 2, cv2.LINE_AA)

        # 2. Arm bones (Blue)
        for p1_name, p2_name in ARM_CONNECTIONS:
            pt1 = get_pt(p1_name)
            pt2 = get_pt(p2_name)
            if pt1 and pt2:
                cv2.line(img, pt1, pt2, self.COLOR_BLUE_ARMS, 2, cv2.LINE_AA)

        # 3. Leg bones (Orange)
        for p1_name, p2_name in LEG_CONNECTIONS:
            pt1 = get_pt(p1_name)
            pt2 = get_pt(p2_name)
            if pt1 and pt2:
                cv2.line(img, pt1, pt2, self.COLOR_ORANGE_LEGS, 2, cv2.LINE_AA)

        # 4. Keypoint joints (color-coded circles)
        for name, p in landmarks.items():
            pt = (int(p["x"] * w), int(p["y"] * h))
            if name == "nose":
                color = self.COLOR_GREEN_HEAD
                r = 6
            elif "wrist" in name or "elbow" in name or "shoulder" in name:
                color = self.COLOR_BLUE_ARMS
                r = 5
            elif "hip" in name or "knee" in name:
                color = self.COLOR_ORANGE_LEGS
                r = 5
            else:
                color = self.COLOR_MAGENTA
                r = 4

            cv2.circle(img, pt, r, color, -1, cv2.LINE_AA)

    def render(
        self,
        frame: np.ndarray,
        tracks: List[Dict[str, Any]],
        active_alerts: Dict[int, Dict[str, Any]],
        fps: float,
        camera_name: str = "Camera 01",
        processing_ms: float = 0.0,
        detected_bags: Optional[List[Dict[str, Any]]] = None,
        detected_items: Optional[List[Dict[str, Any]]] = None,
        all_poses: Optional[List[Dict[str, Any]]] = None
    ) -> np.ndarray:
        """Renders surveillance video with exact reference bounding box, banner, and skeleton."""
        output = frame.copy()
        h, w = output.shape[:2]

        # 1. Draw Skeletons
        if all_poses:
            for p_data in all_poses:
                lm = p_data.get("landmarks", {})
                self.draw_skeleton(output, lm)

        # 2. Render Tracked Persons with Reference-Style Boxes and Banners
        for track in tracks:
            tid = track["track_id"]
            box = track["box_xyxy"]
            x1, y1, x2, y2 = [int(v) for v in box]

            # Constrain to frame boundaries
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w - 1, x2)
            y2 = min(h - 1, y2)

            is_alert = tid in active_alerts

            if is_alert:
                alert_info = active_alerts[tid]
                b_name = alert_info.get("behavior_name", "CONCEALMENT")
                conf = alert_info.get("confidence", 0.0)

                # Solid RED box around person
                cv2.rectangle(output, (x1, y1), (x2, y2), self.COLOR_RED, 2)

                # Magenta filled banner with "Suspicious"
                banner_text = "Suspicious"
                text_font = cv2.FONT_HERSHEY_SIMPLEX
                text_scale = 0.65
                text_thick = 2
                (tw, th), baseline = cv2.getTextSize(banner_text, text_font, text_scale, text_thick)

                # Banner box position
                bx1 = max(0, x1)
                by2 = max(th + 10, y1)
                by1 = max(0, by2 - th - 12)
                bx2 = min(w, bx1 + tw + 16)

                cv2.rectangle(output, (bx1, by1), (bx2, by2), self.COLOR_MAGENTA, -1)
                cv2.putText(
                    output,
                    banner_text,
                    (bx1 + 8, by2 - 6),
                    text_font,
                    text_scale,
                    self.COLOR_WHITE,
                    text_thick,
                    cv2.LINE_AA
                )

                # Subtitle tag with specific concealment category and confidence
                tag_text = f"{b_name.upper()} ({conf * 100:.0f}%)"
                (tag_w, tag_h), _ = cv2.getTextSize(tag_text, text_font, 0.40, 1)
                tag_y1 = by2 + 2
                tag_y2 = min(h, tag_y1 + tag_h + 8)
                cv2.rectangle(output, (bx1, tag_y1), (bx1 + tag_w + 12, tag_y2), (0, 0, 180), -1)
                cv2.putText(
                    output,
                    tag_text,
                    (bx1 + 6, tag_y2 - 4),
                    text_font,
                    0.40,
                    self.COLOR_WHITE,
                    1,
                    cv2.LINE_AA
                )

            else:
                # Solid GREEN box around person
                cv2.rectangle(output, (x1, y1), (x2, y2), self.COLOR_GREEN, 2)

                # Magenta filled banner with "Normal"
                banner_text = "Normal"
                text_font = cv2.FONT_HERSHEY_SIMPLEX
                text_scale = 0.65
                text_thick = 2
                (tw, th), baseline = cv2.getTextSize(banner_text, text_font, text_scale, text_thick)

                bx1 = max(0, x1)
                by2 = max(th + 10, y1)
                by1 = max(0, by2 - th - 12)
                bx2 = min(w, bx1 + tw + 16)

                cv2.rectangle(output, (bx1, by1), (bx2, by2), self.COLOR_MAGENTA, -1)
                cv2.putText(
                    output,
                    banner_text,
                    (bx1 + 8, by2 - 6),
                    text_font,
                    text_scale,
                    self.COLOR_WHITE,
                    text_thick,
                    cv2.LINE_AA
                )

        # 3. Clean, unobtrusive Top-Right HUD Badge (FPS & Live Status)
        hud_text = f"LIVE | FPS: {fps:.1f}"
        (hw, hh), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(output, (w - hw - 24, 8), (w - 8, 8 + hh + 12), (20, 20, 20), -1)
        cv2.putText(
            output,
            hud_text,
            (w - hw - 16, 8 + hh + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0) if fps >= 15 else (0, 200, 255),
            1,
            cv2.LINE_AA
        )

        return output

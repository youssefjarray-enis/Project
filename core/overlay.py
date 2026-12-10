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
        self.COLOR_OBJECT = (230, 200, 0)       # Untouched detected object (Cyan-Teal in BGR)
        self.COLOR_TOUCHED = (0, 140, 255)      # Touched object highlight (Bright Orange in BGR)
        self.COLOR_TOUCH_LINK = (0, 255, 255)   # Contact connection line & point (Yellow in BGR)

    def draw_skeleton(self, img: np.ndarray, landmarks: Dict[str, Any]):
        """Draws clean, color-coded human skeleton keypoints and bones matching reference."""
        if not landmarks:
            return

        h, w = img.shape[:2]

        def get_pt(name: str, min_vis: float = 0.0):
            p = landmarks.get(name)
            if p and float(p.get("visibility", 1.0)) >= min_vis:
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

        # 2b. Hand finger hints (Blue) when visible
        for side in ("left", "right"):
            wrist_pt = get_pt(f"{side}_wrist", min_vis=0.25)
            if not wrist_pt:
                continue
            for finger in ("index", "thumb", "pinky"):
                f_pt = get_pt(f"{side}_{finger}", min_vis=0.25)
                if f_pt:
                    cv2.line(img, wrist_pt, f_pt, self.COLOR_BLUE_ARMS, 1, cv2.LINE_AA)

        # 3. Leg bones (Orange)
        for p1_name, p2_name in LEG_CONNECTIONS:
            pt1 = get_pt(p1_name)
            pt2 = get_pt(p2_name)
            if pt1 and pt2:
                cv2.line(img, pt1, pt2, self.COLOR_ORANGE_LEGS, 2, cv2.LINE_AA)

        # 4. Keypoint joints (color-coded circles)
        for name, p in landmarks.items():
            is_finger = any(f in name for f in ("index", "thumb", "pinky"))
            if is_finger and float(p.get("visibility", 1.0)) < 0.25:
                continue
            pt = (int(p["x"] * w), int(p["y"] * h))
            if name == "nose":
                color = self.COLOR_GREEN_HEAD
                r = 6
            elif is_finger:
                color = self.COLOR_TOUCH_LINK
                r = 4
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

    def _draw_objects_and_touches(
        self,
        output: np.ndarray,
        objects: List[Dict[str, Any]],
        hand_touches: List[Dict[str, Any]],
        obj_touches: List[Dict[str, Any]],
    ):
        """Draws detected objects, highlights touched objects, and renders contact links."""
        h, w = output.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        for obj in objects:
            box = obj.get("box_xyxy", [0, 0, 0, 0])
            ox1, oy1, ox2, oy2 = [int(v) for v in box]
            ox1 = max(0, min(w - 1, ox1))
            oy1 = max(0, min(h - 1, oy1))
            ox2 = max(0, min(w - 1, ox2))
            oy2 = max(0, min(h - 1, oy2))

            cls_name = obj.get("class_name", "object")
            conf = float(obj.get("confidence", 0.0))
            is_touched = bool(obj.get("is_touched", False))
            touched_by = obj.get("touched_by", [])

            if is_touched:
                color = self.COLOR_TOUCHED
                cv2.rectangle(output, (ox1, oy1), (ox2, oy2), color, 3)

                # Highlighted corner brackets
                corner_len = max(8, min(18, (ox2 - ox1) // 4, (oy2 - oy1) // 4))
                for cx, cy, dx, dy in [
                    (ox1, oy1, 1, 1),
                    (ox2, oy1, -1, 1),
                    (ox1, oy2, 1, -1),
                    (ox2, oy2, -1, -1),
                ]:
                    cv2.line(output, (cx, cy), (cx + dx * corner_len, cy), self.COLOR_TOUCH_LINK, 3)
                    cv2.line(output, (cx, cy), (cx, cy + dy * corner_len), self.COLOR_TOUCH_LINK, 3)

                by_str = ", ".join(touched_by[:2])
                label = f"TOUCHED: {cls_name.upper()} [{by_str}]" if by_str else f"TOUCHED: {cls_name.upper()}"
                (lw_t, lh_t), _ = cv2.getTextSize(label, font, 0.48, 1)
                ly2 = max(lh_t + 8, oy1)
                ly1 = max(0, ly2 - lh_t - 8)
                lx2 = min(w, ox1 + lw_t + 12)
                cv2.rectangle(output, (ox1, ly1), (lx2, ly2), (0, 95, 220), -1)
                cv2.putText(output, label, (ox1 + 6, ly2 - 4), font, 0.48, self.COLOR_WHITE, 1, cv2.LINE_AA)
            else:
                color = self.COLOR_OBJECT
                cv2.rectangle(output, (ox1, oy1), (ox2, oy2), color, 2)
                label = f"{cls_name} ({conf * 100:.0f}%)"
                (lw_t, lh_t), _ = cv2.getTextSize(label, font, 0.42, 1)
                ly2 = max(lh_t + 6, oy1)
                ly1 = max(0, ly2 - lh_t - 6)
                lx2 = min(w, ox1 + lw_t + 10)
                cv2.rectangle(output, (ox1, ly1), (lx2, ly2), (90, 75, 0), -1)
                cv2.putText(output, label, (ox1 + 5, ly2 - 3), font, 0.42, self.COLOR_WHITE, 1, cv2.LINE_AA)

        # Hand <-> Object contact lines
        for evt in hand_touches:
            hp = (int(evt["hand_point"][0]), int(evt["hand_point"][1]))
            cp = (int(evt["contact_point"][0]), int(evt["contact_point"][1]))
            cv2.line(output, hp, cp, self.COLOR_TOUCH_LINK, 2, cv2.LINE_AA)
            cv2.circle(output, hp, 6, self.COLOR_TOUCH_LINK, -1, cv2.LINE_AA)
            cv2.circle(output, cp, 7, self.COLOR_TOUCHED, 2, cv2.LINE_AA)

        # Object <-> Object contact lines
        for evt in obj_touches:
            pa = (int(evt["point_a"][0]), int(evt["point_a"][1]))
            pb = (int(evt["point_b"][0]), int(evt["point_b"][1]))
            cm = (int(evt["contact_point"][0]), int(evt["contact_point"][1]))
            cv2.line(output, pa, pb, self.COLOR_TOUCH_LINK, 2, cv2.LINE_AA)
            cv2.circle(output, cm, 7, self.COLOR_TOUCH_LINK, -1, cv2.LINE_AA)
            cv2.circle(output, cm, 10, self.COLOR_TOUCHED, 2, cv2.LINE_AA)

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
        all_poses: Optional[List[Dict[str, Any]]] = None,
        touch_result: Optional[Dict[str, Any]] = None
    ) -> np.ndarray:
        """Renders surveillance video with exact reference bounding box, banner, skeleton, and object touch overlay."""
        output = frame.copy()
        h, w = output.shape[:2]

        # 1. Draw Skeletons
        if all_poses:
            for p_data in all_poses:
                lm = p_data.get("landmarks", {})
                self.draw_skeleton(output, lm)

        # 1b. Draw Detected Objects & Touched Object Highlights
        if touch_result is not None:
            objects = touch_result.get("objects", [])
            hand_touches = touch_result.get("hand_object_touches", [])
            obj_touches = touch_result.get("object_object_touches", [])
            self._draw_objects_and_touches(output, objects, hand_touches, obj_touches)
        else:
            fallback_objs = list(detected_bags or []) + list(detected_items or [])
            if fallback_objs:
                self._draw_objects_and_touches(output, fallback_objs, [], [])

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

                # Subtitle tag with specific concealment category, hidden object, and confidence
                concealed_objs = alert_info.get("concealed_objects", [])
                obj_tag = f" [HIDDEN: {', '.join(concealed_objs[:2])}]" if concealed_objs else ""
                tag_text = f"{b_name.upper()}{obj_tag} ({conf * 100:.0f}%)"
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

        # 4. Top-Left Touch Status Pill when any object is touched
        if touch_result and touch_result.get("touched_objects"):
            touched_names = []
            for o in touch_result["touched_objects"]:
                name = o.get("class_name", "object")
                by = ", ".join(o.get("touched_by", [])[:1])
                touched_names.append(f"{name} ({by})" if by else name)
            touch_banner = "TOUCHED: " + " | ".join(touched_names[:2])
            (tw_b, th_b), _ = cv2.getTextSize(touch_banner, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            cv2.rectangle(output, (8, 8), (min(w - 8, 24 + tw_b), 8 + th_b + 12), (0, 95, 220), -1)
            cv2.putText(
                output,
                touch_banner,
                (16, 8 + th_b + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                self.COLOR_WHITE,
                1,
                cv2.LINE_AA
            )

        return output

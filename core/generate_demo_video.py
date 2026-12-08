"""Generates a synthetic retail test video with simulated person kinematics.

Ensures the system can be thoroughly demonstrated and tested even when no physical
USB webcam or RTSP feed is connected.
"""

import os
import cv2
import numpy as np
from pathlib import Path

def generate_demo_surveillance_video(
    output_path: str = "storage/synthetic_demo.mp4",
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    duration_sec: int = 10
):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = fps * duration_sec

    # Simulated person parameters
    px = 300
    py = 350
    pw = 140
    ph = 300

    for i in range(total_frames):
        # Create retail aisle background (shelves on sides, tile floor)
        frame = np.full((height, width, 3), 40, dtype=np.uint8)

        # Floor tiles
        for ty in range(300, height, 40):
            cv2.line(frame, (0, ty), (width, ty), (55, 55, 60), 1)
        for tx in range(0, width, 60):
            cv2.line(frame, (tx, 300), (tx, height), (55, 55, 60), 1)

        # Store shelves on left and right
        cv2.rectangle(frame, (20, 100), (200, 680), (70, 70, 85), -1)
        cv2.rectangle(frame, (width - 200, 100), (width - 20, 680), (70, 70, 85), -1)

        # Shelf merchandise blocks
        for sy in range(130, 650, 60):
            cv2.rectangle(frame, (30, sy), (190, sy + 40), (120, 90, 80), -1)
            cv2.rectangle(frame, (width - 190, sy), (width - 30, sy + 40), (90, 120, 80), -1)

        # Person motion: walks forward across the aisle
        px = 350 + int(300 * (i / float(total_frames)))
        # Bobbing walking motion
        bob = int(6 * np.sin(i * 0.4))
        cur_y = py + bob

        # Person drawing (Head, Torso, Arms, Legs)
        # Head
        cv2.circle(frame, (px + pw // 2, cur_y + 35), 28, (210, 180, 160), -1)
        # Torso (jacket/shirt)
        cv2.rectangle(frame, (px + 25, cur_y + 70), (px + pw - 25, cur_y + 190), (45, 80, 140), -1)
        # Legs / Pants
        cv2.rectangle(frame, (px + 30, cur_y + 190), (px + 60, cur_y + 290), (40, 40, 50), -1)
        cv2.rectangle(frame, (px + 80, cur_y + 190), (px + 110, cur_y + 290), (40, 40, 50), -1)

        # Arms kinematics:
        # Frames 90 to 180 (seconds 3 to 6): Hand moves down to hip pocket and dwells!
        left_hand_x = px + 15
        left_hand_y = cur_y + 150
        right_hand_x = px + pw - 15
        right_hand_y = cur_y + 150

        if 90 <= i <= 200:
            # Reaches down into pocket area
            right_hand_x = px + pw - 28
            right_hand_y = cur_y + 195  # Pocket level
        else:
            right_hand_x = px + pw - 10 + int(10 * np.sin(i * 0.4))
            right_hand_y = cur_y + 150 + int(15 * np.cos(i * 0.4))

        # Arms
        cv2.line(frame, (px + 30, cur_y + 80), (left_hand_x, left_hand_y), (45, 80, 140), 12)
        cv2.line(frame, (px + pw - 30, cur_y + 80), (right_hand_x, right_hand_y), (45, 80, 140), 12)

        # Hands
        cv2.circle(frame, (left_hand_x, left_hand_y), 9, (210, 180, 160), -1)
        cv2.circle(frame, (right_hand_x, right_hand_y), 9, (210, 180, 160), -1)

        out.write(frame)

    out.release()
    print(f"Generated synthetic retail surveillance demo video at: {output_path}")

if __name__ == "__main__":
    generate_demo_surveillance_video()

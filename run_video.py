"""VisShop AI — Run on Video File (Direct Execution for PyCharm).

Usage in PyCharm:
    Simply right-click and select "Run 'run_video'"
    Or run from terminal:
        python run_video.py --input sac.mp4 --output output_sac.mp4 --show
"""

import os
import sys

# Ensure pkg_resources is available for deep_sort_realtime in any PyCharm virtualenv
try:
    import pkg_resources
except ImportError:
    try:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "setuptools"])
        import pkg_resources
    except Exception:
        import types
        import importlib.util
        dummy_pkg = types.ModuleType("pkg_resources")
        def _resource_filename(pkg_name, resource_path):
            spec = importlib.util.find_spec(pkg_name)
            if spec and spec.origin:
                pkg_dir = os.path.dirname(spec.origin)
                return os.path.join(pkg_dir, resource_path)
            return resource_path
        dummy_pkg.resource_filename = _resource_filename
        sys.modules["pkg_resources"] = dummy_pkg

# Ensure protobuf is <5.0.0 for MediaPipe compatibility
try:
    import google.protobuf as _pb
    _pb_major = int(_pb.__version__.split(".")[0])
    if _pb_major >= 5:
        import subprocess
        print("⚠️ Protobuf v5+ detected (incompatible with MediaPipe). Auto-installing protobuf 4.25...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "protobuf>=3.20.2,<5.0.0"])
except Exception:
    pass

import time
import argparse
import yaml
import cv2
import numpy as np

# Ensure project root is in python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.pipeline import SurveillancePipeline
from database.database import DatabaseManager

def process_video(
    input_path: str = "sac.mp4",
    output_path: str = "output_sac.mp4",
    show_window: bool = True,
    device_mode: str = "auto"
):
    print("=" * 70)
    print("🛡️  VISSHOP AI — VIDEO PROCESSING PIPELINE")
    print("=" * 70)

    if not os.path.exists(input_path):
        print(f"❌ Error: Input video file not found: {input_path}")
        print("Please check the file path and try again.")
        return

    # 1. Load Configurations
    with open("config/settings.yaml", "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    with open("config/thresholds.yaml", "r", encoding="utf-8") as f:
        thresholds = yaml.safe_load(f)

    if device_mode != "auto":
        settings["system"]["device_mode"] = device_mode

    # 2. Open Input Video to inspect properties
    cap_probe = cv2.VideoCapture(input_path)
    if not cap_probe.isOpened():
        print(f"❌ Error: OpenCV cannot open video file: {input_path}")
        return

    in_width = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    in_fps = cap_probe.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_probe.release()

    print(f"📹 Input Video:  {input_path}")
    print(f"📐 Resolution:   {in_width}x{in_height} (Native resolution preserved)")
    print(f"⏱️  Framerate:    {in_fps:.1f} FPS")
    print(f"🎞️  Total Frames: {total_frames if total_frames > 0 else 'Unknown'}")
    print(f"💾 Output Video: {output_path}")
    print("-" * 70)

    # 3. Setup Video Writer (Preserve native input aspect ratio and resolution)
    out_w, out_h = in_width, in_height
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(output_path, fourcc, in_fps, (out_w, out_h))

    # 4. Initialize Database & Pipeline
    db = DatabaseManager(db_path="storage/visshop.db", schema_path="database/schema.sql")
    
    print("🚀 Initializing AI Models (YOLOv11n, DeepSORT, MediaPipe Holistic)...")
    pipeline = SurveillancePipeline(
        camera_id="cam_video_file",
        source=input_path,
        camera_name="Video Analysis (sac.mp4)",
        settings_config=settings,
        thresholds_config=thresholds,
        db_manager=db
    )
    pipeline.is_running = True

    # Do not loop the input file when running batch video processing
    pipeline.capture.is_file_source = False
    print(
        f"⚙️  FPS Adaptation: {pipeline.source_fps:.1f} FPS (scale={pipeline.fps_scale:.2f}x) -> "
        f"touch>={pipeline.concealment_tracker.min_touch_frames}f, "
        f"disappear>={pipeline.concealment_tracker.disappear_confirm_frames}f, "
        f"near_body>={pipeline.concealment_tracker.near_body_stable_frames}f, "
        f"window={pipeline.filter.window_size}f"
    )

    print("⚡ Processing frames... (Press 'Q' in the window to stop early)")
    frame_idx = 0
    t_start = time.time()
    alerts_count = 0
    touch_events_count = 0
    prev_touch_keys = set()

    try:
        while True:
            ret, frame, telemetry = pipeline.process_single_frame()
            if not ret or frame is None:
                break

            frame_idx += 1
            out_writer.write(frame)

            new_alerts = telemetry.get("new_alerts", [])
            if new_alerts:
                alerts_count += len(new_alerts)
                for alert in new_alerts:
                    print(f"  🚨 [FRAME {frame_idx}] POTENTIAL {alert['behavior_category'].upper()} detected! "
                          f"Person #{alert['tracking_id']} (Conf: {alert['confidence_score']:.2f})")

            # Log new object-touch interactions (hand <-> object and object <-> object)
            curr_touch_keys = set()
            for ht in telemetry.get("hand_object_touches", []):
                key = ("hand", ht["track_id"], ht["hand"], ht["object_class"])
                curr_touch_keys.add(key)
                if key not in prev_touch_keys:
                    touch_events_count += 1
                    print(
                        f"  ✋ [FRAME {frame_idx}] OBJECT TOUCHED: {ht['object_class'].upper()} "
                        f"by Person #{ht['track_id']} ({ht['hand_label']}) [Score: {ht['touch_score']:.2f}]"
                    )
            for ot in telemetry.get("object_object_touches", []):
                pair = tuple(sorted((ot["object_a_class"], ot["object_b_class"])))
                key = ("obj", pair[0], pair[1])
                curr_touch_keys.add(key)
                if key not in prev_touch_keys:
                    touch_events_count += 1
                    print(
                        f"  🔗 [FRAME {frame_idx}] OBJECT CONTACT: {ot['object_a_class'].upper()} "
                        f"<-> {ot['object_b_class'].upper()} (dist: {ot['distance_px']}px)"
                    )
            for co in telemetry.get("concealed_objects", []):
                key = ("concealed", co["track_id"], co["object_id"])
                curr_touch_keys.add(key)
                if key not in prev_touch_keys:
                    print(
                        f"  🕵️ [FRAME {frame_idx}] CONCEALED OBJECT: {co['object_class'].upper()} "
                        f"by Person #{co['track_id']} -> {co['behavior_category'].upper()} "
                        f"(Conf: {co['confidence']:.2f})"
                    )
            prev_touch_keys = curr_touch_keys

            # Progress print
            if frame_idx % 15 == 0 or frame_idx == total_frames:
                pct = (frame_idx / total_frames * 100) if total_frames > 0 else 0
                elapsed = time.time() - t_start
                fps_proc = frame_idx / elapsed if elapsed > 0 else 0
                print(
                    f"  Frame {frame_idx}/{total_frames} ({pct:.1f}%) | Speed: {fps_proc:.1f} FPS | "
                    f"Active Alerts: {len(pipeline.alert_manager.active_alerts)} | "
                    f"Touched Objects: {telemetry.get('touched_objects_count', 0)}"
                )

            # Display window if requested
            if show_window:
                # Resize display if screen is small
                disp = cv2.resize(frame, (960, 540))
                cv2.imshow("VisShop AI — Video Processing (sac.mp4)", disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' or ESC
                    print("⏹️ Stopped by user.")
                    break

    except KeyboardInterrupt:
        print("\n⏹️ Interrupted by user.")
    finally:
        out_writer.release()
        pipeline.release()
        if show_window:
            cv2.destroyAllWindows()

    total_time = time.time() - t_start
    avg_fps = frame_idx / total_time if total_time > 0 else 0

    print("=" * 70)
    print("✅ PROCESSING COMPLETE!")
    print(f"🎞️  Frames Processed: {frame_idx}")
    print(f"⏱️  Total Time:       {total_time:.2f} seconds ({avg_fps:.1f} FPS)")
    print(f"🚨 Total Incidents Flagged: {alerts_count}")
    print(f"✋ Total Touch Events:      {touch_events_count}")
    print(f"📁 Output Video Saved:      {os.path.abspath(output_path)}")
    print(f"🖼️  Snapshots Directory:     {os.path.abspath('storage/snapshots')}")
    print(f"📊 Database Records:        {os.path.abspath('storage/visshop.db')}")
    print("=" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VisShop AI Video Processor")
    parser.add_argument("--input", "-i", type=str, default="sac.mp4", help="Path to input video file (e.g. sac.mp4)")
    parser.add_argument("--output", "-o", type=str, default="output_sac.mp4", help="Path to save output video (e.g. output_sac.mp4)")
    parser.add_argument("--show", "-s", action="store_true", default=True, help="Display live OpenCV window during processing")
    parser.add_argument("--no-show", dest="show", action="store_false", help="Run in headless mode without window")
    parser.add_argument("--device", "-d", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Inference device")
    args = parser.parse_args()

    process_video(
        input_path=args.input,
        output_path=args.output,
        show_window=args.show,
        device_mode=args.device
    )

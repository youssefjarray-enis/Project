"""Page 6: System Configuration & Parameter Tuning."""
import yaml
import streamlit as st
from typing import Dict, Any
from database.database import DatabaseManager

def render_settings_page(db: DatabaseManager, settings_path: str = "config/settings.yaml", thresholds_path: str = "config/thresholds.yaml"):
    st.markdown("## System & Algorithm Configuration")
    st.markdown("<p style='color: #8E95A5; margin-top: -10px;'>Fine-tune neural network detectors, anti-false-positive filters, and retention policies.</p>", unsafe_allow_html=True)

    # Load current settings from YAML
    try:
        with open(settings_path, "r", encoding="utf-8") as f:
            settings = yaml.safe_load(f)
    except Exception:
        settings = {}

    try:
        with open(thresholds_path, "r", encoding="utf-8") as f:
            thresholds = yaml.safe_load(f)
    except Exception:
        thresholds = {}

    with st.form("settings_form"):
        # Section 1: AI Perception & Hardware Mode
        st.markdown("#### 1. Perception & Compute Optimization")
        col_dev, col_model = st.columns(2)

        with col_dev:
            current_dev = settings.get("system", {}).get("device_mode", "auto")
            new_dev = st.selectbox(
                "Hardware Acceleration Mode",
                options=["auto", "cuda", "cpu"],
                index=["auto", "cuda", "cpu"].index(current_dev) if current_dev in ["auto", "cuda", "cpu"] else 0,
                help="Auto selects NVIDIA GPU CUDA if available, otherwise optimized CPU inference."
            )

        with col_model:
            current_model = settings.get("detection", {}).get("primary_model", "models/yolo11n.pt")
            new_model = st.selectbox(
                "Primary YOLO Detector",
                options=["models/yolo11n.pt", "models/yolov8n.pt", "custom"],
                index=0 if "yolo11n" in current_model else 1
            )

        col_conf, col_iou, col_skip = st.columns(3)
        with col_conf:
            conf_th = st.slider("Person Detection Confidence", 0.20, 0.90, float(settings.get("detection", {}).get("confidence_threshold", 0.50)), 0.05)
        with col_iou:
            iou_th = st.slider("Detection NMS IoU", 0.20, 0.90, float(settings.get("detection", {}).get("iou_threshold", 0.45)), 0.05)
        with col_skip:
            pose_skip = st.number_input("Pose Inference Interval (Frames)", min_value=1, max_value=6, value=int(settings.get("pose", {}).get("pose_frame_interval_cpu", 2)))

        st.markdown("<hr style='border-color: #262A36; margin: 15px 0;'>", unsafe_allow_html=True)

        # Section 2: Behavioral Concealment Thresholds
        st.markdown("#### 2. Concealment Behavior Baseline Thresholds")
        st.caption("Initial activation triggers for the four surveillance behavior categories:")

        behaviors = thresholds.get("behaviors", {})
        b_c1, b_c2 = st.columns(2)

        with b_c1:
            th_pocket = st.slider(
                "Pocket Concealment Threshold",
                0.50, 0.95,
                float(behaviors.get("pocket_concealment", {}).get("threshold", 0.72)),
                0.01
            )
            th_clothing = st.slider(
                "Under-Clothing Concealment Threshold",
                0.50, 0.95,
                float(behaviors.get("under_clothing_concealment", {}).get("threshold", 0.78)),
                0.01
            )

        with b_c2:
            th_backpack = st.slider(
                "Backpack Concealment Threshold",
                0.50, 0.95,
                float(behaviors.get("backpack_concealment", {}).get("threshold", 0.70)),
                0.01
            )
            th_handbag = st.slider(
                "Handbag Concealment Threshold",
                0.50, 0.95,
                float(behaviors.get("handbag_concealment", {}).get("threshold", 0.75)),
                0.01
            )

        st.markdown("<hr style='border-color: #262A36; margin: 15px 0;'>", unsafe_allow_html=True)

        # Section 3: Four-Level Anti-False-Positive Filter
        st.markdown("#### 3. Four-Level False Alert Mitigation Parameters")
        flt_c1, flt_c2, flt_c3 = st.columns(3)

        with flt_c1:
            win_size = st.number_input("Temporal Smoothing Window", min_value=5, max_value=60, value=int(settings.get("filter", {}).get("sliding_window_size", 20)))
        with flt_c2:
            hyst_act = st.slider("Hysteresis Activation", 0.50, 0.90, float(settings.get("filter", {}).get("hysteresis_activation", 0.68)), 0.01)
            hyst_deact = st.slider("Hysteresis Deactivation", 0.20, 0.60, float(settings.get("filter", {}).get("hysteresis_deactivation", 0.35)), 0.01)
        with flt_c3:
            cooldown = st.number_input("Alert Cooldown (Seconds)", min_value=1.0, max_value=30.0, value=float(settings.get("filter", {}).get("cooldown_seconds", 3.0)), step=0.5)
            retention_days = st.number_input("Snapshot Retention (Days)", min_value=1, max_value=365, value=int(settings.get("storage", {}).get("retention_days", 30)))

        save_btn = st.form_submit_button("Save & Apply All Settings", type="primary", use_container_width=True)

        if save_btn:
            # Update dictionary structures
            settings.setdefault("system", {})["device_mode"] = new_dev
            settings.setdefault("detection", {})["primary_model"] = new_model
            settings["detection"]["confidence_threshold"] = conf_th
            settings["detection"]["iou_threshold"] = iou_th
            settings.setdefault("pose", {})["pose_frame_interval_cpu"] = pose_skip
            settings.setdefault("filter", {})["sliding_window_size"] = win_size
            settings["filter"]["hysteresis_activation"] = hyst_act
            settings["filter"]["hysteresis_deactivation"] = hyst_deact
            settings["filter"]["cooldown_seconds"] = cooldown
            settings.setdefault("storage", {})["retention_days"] = retention_days

            behaviors.setdefault("pocket_concealment", {})["threshold"] = th_pocket
            behaviors.setdefault("under_clothing_concealment", {})["threshold"] = th_clothing
            behaviors.setdefault("backpack_concealment", {})["threshold"] = th_backpack
            behaviors.setdefault("handbag_concealment", {})["threshold"] = th_handbag
            thresholds["behaviors"] = behaviors

            # Write back to YAML
            try:
                with open(settings_path, "w", encoding="utf-8") as f:
                    yaml.dump(settings, f, default_flow_style=False)
                with open(thresholds_path, "w", encoding="utf-8") as f:
                    yaml.dump(thresholds, f, default_flow_style=False)
                st.success("All configuration parameters safely persisted!")
            except Exception as e:
                st.error(f"Failed to persist settings: {e}")

    st.markdown("<hr style='border-color: #262A36; margin: 20px 0;'>", unsafe_allow_html=True)
    st.markdown("#### Privacy & Retention Purge")
    purge_col1, purge_col2 = st.columns([3, 1])
    with purge_col1:
        st.caption("Enforce data protection by manually purging expired snapshots and resolved records older than configured retention period.")
    with purge_col2:
        if st.button("Purge Expired Data", type="secondary", use_container_width=True):
            deleted = db.cleanup_old_data(retention_days=retention_days)
            st.success(f"Purge complete. {deleted} expired records removed.")

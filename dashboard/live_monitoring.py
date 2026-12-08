"""Page 2: Live Video Surveillance Monitoring Room."""
import time
import cv2
import streamlit as st
import numpy as np
from typing import Dict, Any, List
from database.database import DatabaseManager
from core.pipeline import SurveillancePipeline

def render_live_monitoring_page(
    db: DatabaseManager,
    settings: Dict[str, Any],
    thresholds: Dict[str, Any],
    camera_configs: List[Dict[str, Any]]
):
    st.markdown("## Live Surveillance Monitoring")
    st.markdown("<p style='color: #8E95A5; margin-top: -10px;'>Real-time AI video telemetry, tracking, and potential concealment detection.</p>", unsafe_allow_html=True)

    # Initialize session states for monitoring
    if "is_monitoring" not in st.session_state:
        st.session_state.is_monitoring = False
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None

    # Top control panel
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([2, 1.2, 1.2, 2.6])

    # Camera selector
    cam_options = {}
    for c in camera_configs:
        cam_options[c["id"]] = f"{c['name']} ({c['type'].upper()})"
    # Also provide built-in fallback options
    cam_options["webcam_0"] = "Default USB Webcam (0)"
    cam_options["synthetic_demo"] = "Built-in Synthetic Aisle Feed"

    with ctrl_col1:
        selected_cam_id = st.selectbox(
            "Select Camera Feed",
            options=list(cam_options.keys()),
            format_func=lambda x: cam_options.get(x, x),
            disabled=st.session_state.is_monitoring
        )

    with ctrl_col2:
        st.write("")
        st.write("")
        if not st.session_state.is_monitoring:
            if st.button("Start Feed", type="primary", use_container_width=True):
                # Resolve camera source
                cam_source = 0
                cam_name = cam_options.get(selected_cam_id, "Camera")
                if selected_cam_id == "webcam_0":
                    cam_source = 0
                elif selected_cam_id == "synthetic_demo":
                    cam_source = "storage/synthetic_demo.mp4"
                else:
                    for c in camera_configs:
                        if c["id"] == selected_cam_id:
                            cam_source = c["source"]
                            cam_name = c["name"]
                            break

                with st.spinner("Initializing AI Models & Neural Pipeline..."):
                    try:
                        pipeline = SurveillancePipeline(
                            camera_id=selected_cam_id,
                            source=cam_source,
                            camera_name=cam_name,
                            settings_config=settings,
                            thresholds_config=thresholds,
                            db_manager=db
                        )
                        pipeline.is_running = True
                        st.session_state.pipeline = pipeline
                        st.session_state.is_monitoring = True
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to start camera feed: {e}")
        else:
            if st.button("Stop Feed", type="secondary", use_container_width=True):
                if st.session_state.pipeline:
                    st.session_state.pipeline.release()
                    st.session_state.pipeline = None
                st.session_state.is_monitoring = False
                st.rerun()

    with ctrl_col3:
        st.write("")
        st.write("")
        if st.session_state.is_monitoring and st.session_state.pipeline:
            pipeline = st.session_state.pipeline
            btn_label = "Resume" if pipeline.is_paused else "Pause"
            if st.button(btn_label, use_container_width=True):
                pipeline.is_paused = not pipeline.is_paused
                st.rerun()

    with ctrl_col4:
        # Telemetry Quick Bar
        if st.session_state.is_monitoring and st.session_state.pipeline:
            pipe = st.session_state.pipeline
            st.markdown(f"""
            <div style="background: #1A1D24; border: 1px solid #2A2E39; border-radius: 6px; padding: 8px 14px; margin-top: 8px;">
                <span style="color: #10B981; font-weight: bold;">LIVE</span> | 
                <span style="color: #9CA3AF;">FPS:</span> <strong>{pipe.current_fps:.1f}</strong> | 
                <span style="color: #9CA3AF;">Latency:</span> <strong>{pipe.processing_latency_ms:.0f} ms</strong> | 
                <span style="color: #9CA3AF;">Device:</span> <strong>{pipe.detector.device.upper()}</strong>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background: #1A1D24; border: 1px solid #2A2E39; border-radius: 6px; padding: 8px 14px; margin-top: 8px;">
                <span style="color: #6B7280; font-weight: bold;">OFFLINE</span> | Ready to stream
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color: #262A36; margin: 12px 0;'>", unsafe_allow_html=True)

    # Main Grid: Left = Video Player, Right = Behavioral Control & Live Alert Feed
    video_col, sidebar_col = st.columns([7, 3])

    with sidebar_col:
        st.markdown("#### Real-time Detection Controls")
        st.caption("Adjust behavioral inference thresholds in real time:")

        # Behavioral threshold controls
        behaviors = thresholds.get("behaviors", {})

        b_pocket = behaviors.get("pocket_concealment", {})
        t_pocket = st.slider(
            "Pocket Concealment",
            min_value=0.50, max_value=0.95,
            value=float(b_pocket.get("threshold", 0.72)),
            step=0.01,
            help="Threshold for hand-to-pocket interaction"
        )
        b_pocket["threshold"] = t_pocket

        b_clothing = behaviors.get("under_clothing_concealment", {})
        t_clothing = st.slider(
            "Under-Clothing Concealment",
            min_value=0.50, max_value=0.95,
            value=float(b_clothing.get("threshold", 0.78)),
            step=0.01,
            help="Threshold for hand-to-torso/clothing insertion"
        )
        b_clothing["threshold"] = t_clothing

        b_backpack = behaviors.get("backpack_concealment", {})
        t_backpack = st.slider(
            "Backpack Concealment",
            min_value=0.50, max_value=0.95,
            value=float(b_backpack.get("threshold", 0.70)),
            step=0.01,
            help="Threshold for hand-to-backpack manipulation"
        )
        b_backpack["threshold"] = t_backpack

        b_handbag = behaviors.get("handbag_concealment", {})
        t_handbag = st.slider(
            "Handbag Concealment",
            min_value=0.50, max_value=0.95,
            value=float(b_handbag.get("threshold", 0.75)),
            step=0.01,
            help="Threshold for repeated hand-to-bag interactions"
        )
        b_handbag["threshold"] = t_handbag

        # Update running pipeline thresholds dynamically
        if st.session_state.pipeline:
            st.session_state.pipeline.alert_manager.update_thresholds(behaviors)

        st.markdown("<hr style='border-color: #262A36; margin: 12px 0;'>", unsafe_allow_html=True)
        st.markdown("#### Live Incident Ticker")
        ticker_placeholder = st.empty()

    with video_col:
        frame_placeholder = st.empty()

        if st.session_state.is_monitoring and st.session_state.pipeline:
            pipeline = st.session_state.pipeline

            # Stream frames continuously
            stop_monitoring = False
            for _ in range(60):  # Stream chunk of 60 frames before allowing Streamlit interaction
                if not st.session_state.is_monitoring:
                    break

                ret, annotated_frame, telemetry = pipeline.process_single_frame()
                if ret and annotated_frame is not None:
                    # Convert BGR to RGB for Streamlit
                    rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

                    # Update ticker
                    active_alerts = pipeline.alert_manager.active_alerts
                    with ticker_placeholder.container():
                        if active_alerts:
                            for tid, alert in active_alerts.items():
                                st.markdown(f"""
                                <div style="
                                    background: #2D1517;
                                    border-left: 4px solid #EF4444;
                                    padding: 8px 12px;
                                    margin-bottom: 8px;
                                    border-radius: 4px;
                                ">
                                    <div style="color: #EF4444; font-weight: bold; font-size: 0.85rem;">
                                        POTENTIAL {alert.get('behavior_name', 'CONCEALMENT').upper()}
                                    </div>
                                    <div style="color: #D1D5DB; font-size: 0.78rem;">
                                        Person ID #{tid} • Score: {alert.get('confidence', 0):.2f}
                                    </div>
                                    <div style="color: #9CA3AF; font-size: 0.72rem;">
                                        Event ID: {alert.get('event_id', '')}
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                        else:
                            st.caption("No active alerts currently detected.")
                else:
                    time.sleep(0.04)

            # Automatically trigger next batch if monitoring remains on
            if st.session_state.is_monitoring:
                time.sleep(0.01)
                st.rerun()
        else:
            # Standby screen
            frame_placeholder.markdown("""
            <div style="
                background: #111317;
                border: 2px dashed #262A36;
                border-radius: 8px;
                height: 480px;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                color: #6B7280;
            ">
                <div style="font-size: 3rem; margin-bottom: 12px;">📹</div>
                <div style="font-size: 1.1rem; font-weight: 600; color: #E5E7EB;">Video Feed Inactive</div>
                <div style="font-size: 0.85rem; margin-top: 6px;">Select a camera source above and click "Start Feed" to begin real-time surveillance.</div>
            </div>
            """, unsafe_allow_html=True)
            with ticker_placeholder.container():
                st.caption("Surveillance is currently in standby mode.")

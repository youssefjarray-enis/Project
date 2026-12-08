"""Page 5: Camera Source Management & Diagnostics."""
import cv2
import streamlit as st
from database.database import DatabaseManager
from database.models import CameraModel

def test_camera_connection(source_val: str, cam_type: str) -> bool:
    """Safely probes a camera source without crashing."""
    try:
        if cam_type == "usb":
            idx = int(source_val) if source_val.isdigit() else 0
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(source_val)

        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            return ret
        return False
    except Exception:
        return False

def render_cameras_page(db: DatabaseManager):
    st.markdown("## Camera Infrastructure Management")
    st.markdown("<p style='color: #8E95A5; margin-top: -10px;'>Configure surveillance camera feeds, USB webcams, RTSP network streams, and resolutions.</p>", unsafe_allow_html=True)

    cameras = db.get_cameras()

    # Layout: Camera List on Left, Add Camera Form on Right
    c_list, c_form = st.columns([1.3, 1])

    with c_form:
        st.markdown("##### Register New Camera Stream")
        with st.form("add_camera_form"):
            cam_id = st.text_input("Camera Identifier", placeholder="e.g. cam_aisle_2").strip()
            cam_name = st.text_input("Display Name", placeholder="e.g. Aisle 2 - Cashier Entrance").strip()
            cam_type = st.selectbox("Stream Type", options=["usb", "rtsp", "file", "ip"])
            
            source_hint = "Device index (0, 1, 2)" if cam_type == "usb" else "RTSP stream URI (rtsp://...) or local video file path"
            cam_source = st.text_input("Source URI / Index", placeholder=source_hint).strip()
            
            w_col, h_col, fps_col = st.columns(3)
            with w_col:
                res_w = st.number_input("Width", value=1280, step=160)
            with h_col:
                res_h = st.number_input("Height", value=720, step=90)
            with fps_col:
                fps = st.number_input("Target FPS", value=25, min_value=5, max_value=60)

            is_enabled = st.checkbox("Enable Immediately", value=True)

            submitted = st.form_submit_button("Register Camera", type="primary", use_container_width=True)

            if submitted:
                if not cam_id or not cam_name or not cam_source:
                    st.error("Please fill in all required camera fields.")
                else:
                    new_cam = CameraModel(
                        id=cam_id,
                        name=cam_name,
                        type=cam_type,
                        source=cam_source,
                        resolution_w=int(res_w),
                        resolution_h=int(res_h),
                        target_fps=int(fps),
                        enabled=is_enabled
                    )
                    db.insert_or_update_camera(new_cam)
                    st.success(f"Camera '{cam_name}' registered successfully.")
                    st.rerun()

    with c_list:
        st.markdown("##### Configured Cameras")
        if not cameras:
            st.info("No cameras configured yet. Add your first camera on the right panel.")
        else:
            for cam in cameras:
                with st.container():
                    st.markdown(f"""
                    <div style="background: #1A1D24; border: 1px solid #2A2E39; border-radius: 8px; padding: 14px 18px; margin-bottom: 12px;">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <div>
                                <strong style="font-size: 1.05rem; color: #FFFFFF;">{cam.name}</strong>
                                <span style="margin-left: 8px; background: #2A2E39; color: #9CA3AF; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; text-transform: uppercase;">{cam.type}</span>
                            </div>
                            <span style="color: {'#10B981' if cam.enabled else '#6B7280'}; font-weight: bold; font-size: 0.85rem;">
                                {'ENABLED' if cam.enabled else 'DISABLED'}
                            </span>
                        </div>
                        <div style="color: #8E95A5; font-size: 0.82rem; margin-top: 6px;">
                            ID: <code>{cam.id}</code> • Source: <code>{cam.source}</code> • Resolution: {cam.resolution_w}x{cam.resolution_h} @ {cam.target_fps} FPS
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    btn_c1, btn_c2, _ = st.columns([1, 1, 2])
                    with btn_c1:
                        if st.button("Test Link", key=f"test_{cam.id}"):
                            with st.spinner("Probing connection..."):
                                ok = test_camera_connection(cam.source, cam.type)
                                if ok:
                                    st.success("Connection OK!")
                                else:
                                    st.error("Connection Failed. Verify device index or stream URI.")
                    with btn_c2:
                        if st.button("Delete", key=f"del_{cam.id}"):
                            db.delete_camera(cam.id)
                            st.rerun()

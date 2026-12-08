"""VisShop AI — Professional Computer Vision Surveillance Assistant.

Main Streamlit Application Entrypoint.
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

import yaml
import streamlit as st
from database.database import DatabaseManager

# Page configuration
st.set_page_config(
    page_title="VisShop AI — Surveillance Assistance System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-End Dark UI CSS
st.markdown("""
<style>
    /* Dark Theme Core */
    .stApp {
        background-color: #0E1117;
        color: #E5E7EB;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    /* Professional Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #14171F;
        border-right: 1px solid #232733;
    }

    /* Metric Cards & Expander */
    div[data-testid="stMetricValue"] {
        font-size: 1.85rem !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
    }

    /* Buttons */
    button[kind="primary"] {
        background-color: #DC2626 !important;
        border: none !important;
        font-weight: 600 !important;
        border-radius: 6px !important;
        transition: all 0.2s ease-in-out;
    }
    button[kind="primary"]:hover {
        background-color: #B91C1C !important;
        box-shadow: 0 4px 12px rgba(220, 38, 38, 0.35) !important;
    }

    button[kind="secondary"] {
        background-color: #1F2430 !important;
        color: #E5E7EB !important;
        border: 1px solid #323846 !important;
        border-radius: 6px !important;
    }

    /* Dividers */
    hr {
        border-color: #232733 !important;
    }

    /* Tables */
    div[data-testid="stDataFrame"] {
        border: 1px solid #232733;
        border-radius: 6px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load configs cached
@st.cache_resource
def get_database_manager() -> DatabaseManager:
    return DatabaseManager(db_path="storage/visshop.db", schema_path="database/schema.sql")

def load_yaml_config(file_path: str):
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}

def main():
    db = get_database_manager()
    settings = load_yaml_config("config/settings.yaml")
    thresholds = load_yaml_config("config/thresholds.yaml")
    camera_cfg = load_yaml_config("config/camera_config.yaml")

    # Sync configured cameras to database
    cameras_from_cfg = camera_cfg.get("cameras", [])
    for c in cameras_from_cfg:
        from database.models import CameraModel
        cam_model = CameraModel(
            id=c["id"],
            name=c["name"],
            type=c["type"],
            source=str(c["source"]),
            resolution_w=c.get("resolution", [1280, 720])[0],
            resolution_h=c.get("resolution", [1280, 720])[1],
            target_fps=c.get("target_fps", 25),
            enabled=c.get("enabled", True)
        )
        db.insert_or_update_camera(cam_model)

    # Sidebar Navigation & Branding
    with st.sidebar:
        st.markdown("""
        <div style="display: flex; align-items: center; margin-bottom: 20px;">
            <div style="background: #DC2626; color: #FFF; border-radius: 8px; width: 38px; height: 38px; display: flex; align-items: center; justify-content: center; font-size: 1.3rem; margin-right: 12px; font-weight: bold;">
                VS
            </div>
            <div>
                <div style="font-weight: 800; font-size: 1.15rem; color: #FFFFFF; letter-spacing: -0.02em;">VISSHOP AI</div>
                <div style="font-size: 0.72rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.08em;">Surveillance Assistance</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<hr style='margin: 10px 0;'>", unsafe_allow_html=True)

        pages = [
            "Overview",
            "Live Monitoring",
            "Alert Center",
            "Analytics",
            "Camera Management",
            "System Settings"
        ]

        icons = ["📊", "📹", "🚨", "📈", "⚙️", "🔧"]

        selected_page = st.radio(
            "Navigation",
            options=pages,
            label_visibility="collapsed"
        )

        st.markdown("<hr style='margin: 20px 0;'>", unsafe_allow_html=True)

        # Sidebar footer
        st.markdown("""
        <div style="font-size: 0.75rem; color: #6B7280; line-height: 1.4;">
            <strong style="color: #9CA3AF;">VisShop AI Core v1.0</strong><br>
            Multi-person tracking & kinematic inference system.<br>
            <em>All alerts require human review.</em>
        </div>
        """, unsafe_allow_html=True)

    # Route page
    if selected_page == "Overview":
        from dashboard.overview import render_overview_page
        render_overview_page(db, pipeline=st.session_state.get("pipeline"))

    elif selected_page == "Live Monitoring":
        from dashboard.live_monitoring import render_live_monitoring_page
        render_live_monitoring_page(
            db=db,
            settings=settings,
            thresholds=thresholds,
            camera_configs=cameras_from_cfg
        )

    elif selected_page == "Alert Center":
        from dashboard.alerts import render_alerts_page
        render_alerts_page(db)

    elif selected_page == "Analytics":
        from dashboard.analytics import render_analytics_page
        render_analytics_page(db)

    elif selected_page == "Camera Management":
        from dashboard.cameras import render_cameras_page
        render_cameras_page(db)

    elif selected_page == "System Settings":
        from dashboard.settings import render_settings_page
        render_settings_page(db)

if __name__ == "__main__":
    main()

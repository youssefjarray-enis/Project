"""Page 1: System Overview and Operations Summary."""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import psutil
import torch
from datetime import datetime
from database.database import DatabaseManager
from dashboard.components.metrics_cards import render_metric_card, render_alert_banner

def render_overview_page(db: DatabaseManager, pipeline=None):
    st.markdown("## Operational Overview")
    st.markdown("<p style='color: #8E95A5; margin-top: -10px;'>High-level surveillance metrics, system health, and incident trends.</p>", unsafe_allow_html=True)

    stats = db.get_event_statistics()
    render_alert_banner(stats["pending_alerts"])

    # Row 1: Key Performance & Operational Indicators
    col1, col2, col3, col4 = st.columns(4)

    # Real hardware metrics
    cpu_percent = psutil.cpu_percent(interval=None)
    ram = psutil.virtual_memory()

    with col1:
        status_text = "MONITORING ACTIVE" if (pipeline and pipeline.is_running) else "SYSTEM STANDBY"
        status_color = "#10B981" if (pipeline and pipeline.is_running) else "#6B7280"
        render_metric_card(
            title="System Status",
            value=status_text,
            subtitle="Device: " + ("GPU (CUDA)" if torch.cuda.is_available() else "CPU (Optimized)"),
            border_accent=status_color
        )

    with col2:
        render_metric_card(
            title="Potential Incidents Today",
            value=str(stats["events_today"]),
            subtitle=f"{stats['total_events']} Total Historical Events",
            delta=f"{stats['pending_alerts']} Unreviewed",
            delta_color="negative" if stats["pending_alerts"] > 0 else "positive"
        )

    with col3:
        current_fps = f"{pipeline.current_fps:.1f} FPS" if pipeline else "25.0 FPS (Nominal)"
        latency = f"{pipeline.processing_latency_ms:.1f} ms" if pipeline else "< 45 ms"
        render_metric_card(
            title="Pipeline Latency",
            value=latency,
            subtitle=f"Measured: {current_fps}",
            border_accent="#3B82F6"
        )

    with col4:
        render_metric_card(
            title="Hardware Utilization",
            value=f"{cpu_percent:.0f}% CPU",
            subtitle=f"RAM: {ram.percent:.0f}% ({ram.used // (1024**3)}G/{ram.total // (1024**3)}G)",
            border_accent="#8B5CF6"
        )

    st.markdown("<hr style='border-color: #262A36; margin: 20px 0;'>", unsafe_allow_html=True)

    # Row 2: Analytics Charts
    c_left, c_right = st.columns([1, 1])

    with c_left:
        st.markdown("##### Incidents by Behavior Category")
        behaviors_data = stats["by_behavior"]
        if behaviors_data:
            labels = [k.replace("_", " ").title() for k in behaviors_data.keys()]
            values = list(behaviors_data.values())
            fig = px.pie(
                names=labels,
                values=values,
                hole=0.45,
                color_discrete_sequence=["#EF4444", "#F59E0B", "#3B82F6", "#10B981"]
            )
            fig.update_layout(
                paper_bgcolor="#16181F",
                plot_bgcolor="#16181F",
                font_color="#E5E7EB",
                margin=dict(t=10, b=10, l=10, r=10),
                height=260
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No behavioral incidents recorded yet.")

    with c_right:
        st.markdown("##### Distribution Across Camera Zones")
        cam_data = stats["by_camera"]
        if cam_data:
            fig_bar = go.Figure(data=[
                go.Bar(
                    x=list(cam_data.keys()),
                    y=list(cam_data.values()),
                    marker_color="#DC2626"
                )
            ])
            fig_bar.update_layout(
                paper_bgcolor="#16181F",
                plot_bgcolor="#16181F",
                font_color="#E5E7EB",
                margin=dict(t=10, b=10, l=10, r=10),
                height=260,
                xaxis=dict(gridcolor="#262A36"),
                yaxis=dict(gridcolor="#262A36")
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No camera activity recorded yet.")

    st.markdown("<hr style='border-color: #262A36; margin: 20px 0;'>", unsafe_allow_html=True)

    # Row 3: Recent Incidents Awaiting Verification
    st.markdown("##### Recent Incidents Requiring Human Verification")
    recent_events = db.get_events(limit=8)
    if recent_events:
        table_rows = []
        for e in recent_events:
            table_rows.append({
                "Event ID": e["id"],
                "Timestamp": e["timestamp"],
                "Camera": e["camera_id"],
                "Track ID": f"Person #{e['tracking_id']}",
                "Potential Behavior": e["behavior_category"].replace("_", " ").title(),
                "Confidence": f"{e['confidence_score']:.2f}",
                "Verification Status": e["status"].replace("_", " ").title()
            })
        st.dataframe(table_rows, use_container_width=True)
    else:
        st.info("No incidents logged in the system.")

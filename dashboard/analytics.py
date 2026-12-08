"""Page 4: Surveillance Analytics & Operational Intelligence."""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from database.database import DatabaseManager

def render_analytics_page(db: DatabaseManager):
    st.markdown("## Surveillance Analytics & Quality Metrics")
    st.markdown("<p style='color: #8E95A5; margin-top: -10px;'>Statistical breakdown of flagged concealment incidents and pipeline performance.</p>", unsafe_allow_html=True)

    events = db.get_events(limit=500)

    if not events:
        st.info("No recorded events yet to generate analytics. Process video feeds to accumulate historical data.")
        return

    df = pd.DataFrame(events)

    # Metric Row
    total_flagged = len(df)
    verified = len(df[df["status"] == "verified_suspicious"])
    false_alarms = len(df[df["status"] == "false_alarm"])
    pending = len(df[df["status"] == "pending_review"])

    # Precision indicator on reviewed alerts
    reviewed_count = verified + false_alarms
    precision_rate = (verified / reviewed_count * 100.0) if reviewed_count > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Events Flagged", total_flagged)
    with m2:
        st.metric("Verified Potential Incidents", verified)
    with m3:
        st.metric("Dismissed False Alarms", false_alarms)
    with m4:
        st.metric("Operator Verification Rate", f"{precision_rate:.1f}%" if reviewed_count > 0 else "N/A", help="Ratio of verified suspicious to total operator-reviewed alerts.")

    st.markdown("<hr style='border-color: #262A36; margin: 15px 0;'>", unsafe_allow_html=True)

    # Row 1 Charts: Incidents Timeline & Behavior Distribution
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("##### Potential Incidents Over Time")
        df["hour"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:00")
        time_counts = df.groupby("hour").size().reset_index(name="incident_count")
        fig_time = px.line(
            time_counts,
            x="hour",
            y="incident_count",
            markers=True,
            line_shape="spline",
            color_discrete_sequence=["#EF4444"]
        )
        fig_time.update_layout(
            paper_bgcolor="#16181F",
            plot_bgcolor="#16181F",
            font_color="#E5E7EB",
            margin=dict(t=15, b=15, l=15, r=15),
            xaxis=dict(gridcolor="#262A36"),
            yaxis=dict(gridcolor="#262A36")
        )
        st.plotly_chart(fig_time, use_container_width=True)

    with c2:
        st.markdown("##### Distribution by Concealment Type")
        behav_counts = df["behavior_category"].value_counts().reset_index()
        behav_counts.columns = ["behavior", "count"]
        behav_counts["behavior_label"] = behav_counts["behavior"].str.replace("_", " ").str.title()
        fig_pie = px.bar(
            behav_counts,
            x="behavior_label",
            y="count",
            color="behavior_label",
            color_discrete_sequence=["#EF4444", "#F59E0B", "#3B82F6", "#10B981"]
        )
        fig_pie.update_layout(
            paper_bgcolor="#16181F",
            plot_bgcolor="#16181F",
            font_color="#E5E7EB",
            showlegend=False,
            margin=dict(t=15, b=15, l=15, r=15),
            xaxis=dict(gridcolor="#262A36"),
            yaxis=dict(gridcolor="#262A36")
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # Row 2 Charts: Average Confidence Scores & Review Status Breakdown
    c3, c4 = st.columns(2)

    with c3:
        st.markdown("##### Average Confidence Scores by Category")
        avg_conf = df.groupby("behavior_category")["confidence_score"].mean().reset_index()
        avg_conf["category"] = avg_conf["behavior_category"].str.replace("_", " ").str.title()
        fig_conf = px.bar(
            avg_conf,
            x="category",
            y="confidence_score",
            range_y=[0.0, 1.0],
            color_discrete_sequence=["#6366F1"]
        )
        fig_conf.update_layout(
            paper_bgcolor="#16181F",
            plot_bgcolor="#16181F",
            font_color="#E5E7EB",
            margin=dict(t=15, b=15, l=15, r=15),
            xaxis=dict(gridcolor="#262A36"),
            yaxis=dict(gridcolor="#262A36")
        )
        st.plotly_chart(fig_conf, use_container_width=True)

    with c4:
        st.markdown("##### Alert Disposition Status")
        status_counts = df["status"].value_counts().reset_index()
        status_counts.columns = ["status", "count"]
        status_counts["status_label"] = status_counts["status"].str.replace("_", " ").str.title()
        fig_status = px.pie(
            status_counts,
            names="status_label",
            values="count",
            hole=0.4,
            color_discrete_sequence=["#EF4444", "#F59E0B", "#10B981", "#6B7280"]
        )
        fig_status.update_layout(
            paper_bgcolor="#16181F",
            plot_bgcolor="#16181F",
            font_color="#E5E7EB",
            margin=dict(t=15, b=15, l=15, r=15)
        )
        st.plotly_chart(fig_status, use_container_width=True)

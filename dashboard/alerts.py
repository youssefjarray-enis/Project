"""Page 3: Incident Management & Alert Center."""
import os
import streamlit as st
from PIL import Image
from database.database import DatabaseManager

def render_alerts_page(db: DatabaseManager):
    st.markdown("## Security Incident Center")
    st.markdown("<p style='color: #8E95A5; margin-top: -10px;'>Review, verify, and resolve potential concealment alerts logged by the AI pipeline.</p>", unsafe_allow_html=True)

    # Filter Bar
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)

    with f_col1:
        status_filter = st.selectbox(
            "Filter Status",
            options=["All", "pending_review", "acknowledged", "verified_suspicious", "false_alarm", "resolved"],
            format_func=lambda x: "All Statuses" if x == "All" else x.replace("_", " ").title()
        )

    with f_col2:
        behavior_filter = st.selectbox(
            "Behavior Category",
            options=["All", "pocket_concealment", "under_clothing_concealment", "backpack_concealment", "handbag_concealment"],
            format_func=lambda x: "All Behaviors" if x == "All" else x.replace("_", " ").title()
        )

    with f_col3:
        cameras = db.get_cameras()
        cam_opts = ["All"] + [c.id for c in cameras]
        camera_filter = st.selectbox("Camera Zone", options=cam_opts)

    with f_col4:
        search_query = st.text_input("Search Incident or Track ID", placeholder="e.g. EVT-1234 or Person #3")

    # Fetch events
    filt_status = None if status_filter == "All" else status_filter
    filt_behavior = None if behavior_filter == "All" else behavior_filter
    filt_camera = None if camera_filter == "All" else camera_filter

    events = db.get_events(
        camera_id=filt_camera,
        behavior_category=filt_behavior,
        status=filt_status,
        limit=50
    )

    # Optional local text search filter
    if search_query:
        sq = search_query.strip().lower()
        events = [
            e for e in events
            if sq in e["id"].lower() or sq in str(e["tracking_id"]).lower() or sq in e["behavior_category"].lower()
        ]

    st.markdown(f"**Showing {len(events)} Incidents**")
    st.markdown("<hr style='border-color: #262A36; margin: 10px 0 20px 0;'>", unsafe_allow_html=True)

    if not events:
        st.info("No matching incidents found.")
        return

    # List incidents as interactive inspection cards
    for event in events:
        eid = event["id"]
        status = event["status"]

        # Color-coded status badge
        if status == "pending_review":
            badge_color = "#EF4444"
            badge_text = "PENDING HUMAN REVIEW"
        elif status == "acknowledged":
            badge_color = "#F59E0B"
            badge_text = "ACKNOWLEDGED"
        elif status == "verified_suspicious":
            badge_color = "#DC2626"
            badge_text = "VERIFIED SUSPICIOUS"
        elif status == "false_alarm":
            badge_color = "#6B7280"
            badge_text = "FALSE ALARM (DISMISSED)"
        else:
            badge_color = "#10B981"
            badge_text = "RESOLVED"

        with st.expander(f"Incident {eid} • {event['behavior_category'].replace('_', ' ').title()} • Score: {event['confidence_score']:.2f} ({badge_text})", expanded=(status == "pending_review")):
            c_img, c_details = st.columns([1, 1.2])

            with c_img:
                snap_path = event.get("snapshot_path")
                if snap_path and os.path.exists(snap_path):
                    try:
                        img = Image.open(snap_path)
                        st.image(img, caption=f"Event Snapshot: {eid}", use_container_width=True)
                    except Exception as e:
                        st.warning(f"Could not load snapshot image: {e}")
                else:
                    st.markdown("""
                    <div style="background: #1F232D; border: 1px dashed #374151; height: 220px; border-radius: 6px; display: flex; align-items: center; justify-content: center; color: #9CA3AF;">
                        Snapshot not available or expired
                    </div>
                    """, unsafe_allow_html=True)

            with c_details:
                st.markdown(f"""
                - **Incident ID:** `{eid}`
                - **Timestamp:** {event['timestamp']}
                - **Camera:** `{event['camera_id']}`
                - **Track ID:** Person #{event['tracking_id']}
                - **Suspected Pattern:** Potential {event['behavior_category'].replace('_', ' ').title()}
                - **Inference Confidence:** **{event['confidence_score']:.2f}**
                - **Current Status:** <span style="color:{badge_color}; font-weight:bold;">{badge_text}</span>
                - **Notes:** {event.get('reviewer_notes') or 'None'}
                """, unsafe_allow_html=True)

                st.markdown("##### Security Operator Action")
                act_col1, act_col2, act_col3 = st.columns(3)

                with act_col1:
                    if st.button("Acknowledge", key=f"ack_{eid}", use_container_width=True):
                        db.update_event_status(eid, "acknowledged", notes="Acknowledged by operator on duty.")
                        st.success("Status updated to Acknowledged.")
                        st.rerun()

                with act_col2:
                    if st.button("Verify Suspicious", key=f"susp_{eid}", type="primary", use_container_width=True):
                        db.update_event_status(eid, "verified_suspicious", notes="Verified by operator: human inspection dispatched.")
                        st.warning("Flagged as Verified Suspicious Incident.")
                        st.rerun()

                with act_col3:
                    if st.button("Mark False Alarm", key=f"false_{eid}", use_container_width=True):
                        db.update_event_status(eid, "false_alarm", notes="Operator verified: normal customer interaction.")
                        st.info("Marked as False Alarm.")
                        st.rerun()

                # Add custom note
                with st.form(key=f"note_form_{eid}"):
                    new_note = st.text_input("Add Operator Log Note", placeholder="Enter notes about this review...")
                    if st.form_submit_button("Save Note"):
                        if new_note.strip():
                            db.update_event_status(eid, status, notes=new_note.strip())
                            st.success("Note saved.")
                            st.rerun()

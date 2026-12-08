"""Reusable Modern UI Metric Cards and Badges for Streamlit Dashboard."""
import streamlit as st
from typing import Optional

def render_metric_card(
    title: str,
    value: str,
    subtitle: Optional[str] = None,
    delta: Optional[str] = None,
    delta_color: str = "normal",
    border_accent: str = "#2A2E39"
):
    """Renders a sleek dark-themed card."""
    card_html = f"""
    <div style="
        background: #1A1D24;
        border: 1px solid {border_accent};
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    ">
        <div style="color: #8E95A5; font-size: 0.82rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;">
            {title}
        </div>
        <div style="color: #FFFFFF; font-size: 1.85rem; font-weight: 700; margin-top: 4px; letter-spacing: -0.02em;">
            {value}
        </div>
    """
    if subtitle:
        card_html += f"""
        <div style="color: #6C7280; font-size: 0.78rem; margin-top: 4px;">
            {subtitle}
        </div>
        """
    if delta:
        d_color = "#10B981" if delta_color == "positive" else ("#EF4444" if delta_color == "negative" else "#9CA3AF")
        card_html += f"""
        <div style="color: {d_color}; font-size: 0.80rem; font-weight: 600; margin-top: 4px;">
            {delta}
        </div>
        """
    card_html += "</div>"
    st.markdown(card_html, unsafe_allow_html=True)


def render_alert_banner(count: int):
    """Renders high-visibility alert banner if active potential incidents exist."""
    if count <= 0:
        return
    st.markdown(f"""
    <div style="
        background: linear-gradient(90deg, #7F1D1D 0%, #991B1B 100%);
        border: 1px solid #DC2626;
        border-radius: 8px;
        padding: 12px 18px;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        color: #FEE2E2;
    ">
        <div>
            <strong style="font-size: 1rem; color: #FFFFFF;">! ATTENTION REQUIRED</strong>
            <span style="margin-left: 10px; font-size: 0.9rem;">
                {count} active potential concealment event(s) awaiting human security verification.
            </span>
        </div>
        <span style="
            background: #DC2626;
            color: #FFFFFF;
            padding: 4px 10px;
            border-radius: 12px;
            font-size: 0.8rem;
            font-weight: 700;
        ">
            ACTIVE
        </span>
    </div>
    """, unsafe_allow_html=True)

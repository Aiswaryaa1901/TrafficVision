"""Component for displaying live vehicle count statistics and category distribution."""

import streamlit as st
import plotly.graph_objects as go
from typing import Dict, Any

from dashboard.config import THEME, CATEGORY_COLORS


def render_live_counts(
    current_count: int,
    cumulative_unique_count: int,
    cumulative_categories: Dict[str, int],
    current_categories: Dict[str, int],
    overall_flow: float,
    congestion_level: str,
):
    """Render prominent KPI stat cards clearly separating Current vs Cumulative Unique counts."""
    cars_cum = cumulative_categories.get("cars", 0)
    bikes_cum = cumulative_categories.get("two_wheelers", 0)
    buses_cum = cumulative_categories.get("buses", 0)
    trucks_cum = cumulative_categories.get("trucks", 0)

    cars_cur = current_categories.get("cars", 0)
    bikes_cur = current_categories.get("two_wheelers", 0)
    buses_cur = current_categories.get("buses", 0)
    trucks_cur = current_categories.get("trucks", 0)

    # Congestion Level Color badge
    status_bg = {
        "FREE": THEME["color_free"],
        "MODERATE": THEME["color_moderate"],
        "HEAVY": THEME["color_heavy"],
        "UNKNOWN": THEME["color_unknown"],
    }.get(congestion_level, THEME["color_unknown"])

    # 1. Top KPI Stat Row: Clear separation of Current vs Cumulative
    col1, col2, col3, col4 = st.columns([1.2, 1.2, 1, 1.2])

    with col1:
        st.markdown(
            f"""
            <div style="background-color: {THEME['card_bg']}; padding: 16px 20px; border-radius: 12px;
                        border: 1px solid {THEME['card_border']}; border-left: 5px solid {THEME['accent_cyan']};">
                <div style="color: {THEME['text_muted']}; font-size: 12px; font-weight: 600; text-transform: uppercase;">
                    🚗 Current Vehicles (In Frame)
                </div>
                <div style="color: {THEME['accent_cyan']}; font-size: 34px; font-weight: 800; margin-top: 4px;">
                    {current_count} <span style="font-size:16px; font-weight:500; color:{THEME['text_muted']};">active</span>
                </div>
                <div style="color: {THEME['text_muted']}; font-size: 12px; margin-top: 2px;">
                    Cars: <b>{cars_cur}</b> | Trucks: <b>{trucks_cur}</b> | Bikes: <b>{bikes_cur}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div style="background-color: {THEME['card_bg']}; padding: 16px 20px; border-radius: 12px;
                        border: 1px solid {THEME['card_border']}; border-left: 5px solid {THEME['accent_blue']};">
                <div style="color: {THEME['text_muted']}; font-size: 12px; font-weight: 600; text-transform: uppercase;">
                    📈 Cumulative Unique Vehicles
                </div>
                <div style="color: {THEME['text_main']}; font-size: 34px; font-weight: 800; margin-top: 4px;">
                    {cumulative_unique_count:,} <span style="font-size:16px; font-weight:500; color:{THEME['text_muted']};">unique IDs</span>
                </div>
                <div style="color: {THEME['text_muted']}; font-size: 12px; margin-top: 2px;">
                    Persistent tracking across session
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div style="background-color: {THEME['card_bg']}; padding: 16px 20px; border-radius: 12px;
                        border: 1px solid {THEME['card_border']}; border-left: 5px solid {CATEGORY_COLORS['two_wheelers']};">
                <div style="color: {THEME['text_muted']}; font-size: 12px; font-weight: 600; text-transform: uppercase;">
                    Two-Wheelers
                </div>
                <div style="color: {THEME['text_main']}; font-size: 34px; font-weight: 800; margin-top: 4px;">
                    {bikes_cum:,}
                </div>
                <div style="color: {THEME['text_muted']}; font-size: 12px; margin-top: 2px;">
                    Current in frame: <b>{bikes_cur}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div style="background-color: {THEME['card_bg']}; padding: 16px 20px; border-radius: 12px;
                        border: 1px solid {THEME['card_border']}; border-left: 5px solid {status_bg};">
                <div style="color: {THEME['text_muted']}; font-size: 12px; font-weight: 600; text-transform: uppercase;">
                    Junction Status
                </div>
                <div style="color: {status_bg}; font-size: 28px; font-weight: 800; margin-top: 4px;">
                    {congestion_level}
                </div>
                <div style="color: {THEME['text_muted']}; font-size: 12px; margin-top: 2px;">
                    Est. Flow: <b>{overall_flow:.1f}</b> veh/min
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 2. Secondary Row: Heavy Vehicles & Distribution Chart
    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2])

    with c1:
        st.markdown(
            f"""
            <div style="background-color: {THEME['card_bg']}; padding: 18px 20px; border-radius: 12px;
                        border: 1px solid {THEME['card_border']}; height: 100%;">
                <div style="color: {THEME['text_muted']}; font-size: 13px; font-weight: 600; text-transform: uppercase; margin-bottom: 12px;">
                    Cumulative Category Breakdown
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="color: {THEME['text_main']}; font-size: 14px;">🚗 Cars:</span>
                    <span style="color: {CATEGORY_COLORS['cars']}; font-size: 18px; font-weight: 700;">{cars_cum:,}</span>
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="color: {THEME['text_main']}; font-size: 14px;">🚌 Buses:</span>
                    <span style="color: {CATEGORY_COLORS['buses']}; font-size: 18px; font-weight: 700;">{buses_cum:,}</span>
                </div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="color: {THEME['text_main']}; font-size: 14px;">🚛 Trucks:</span>
                    <span style="color: {CATEGORY_COLORS['trucks']}; font-size: 18px; font-weight: 700;">{trucks_cum:,}</span>
                </div>
                <div style="border-top: 1px solid {THEME['card_border']}; padding-top: 8px; margin-top: 8px;">
                    <span style="color: {THEME['text_muted']}; font-size: 12px;">Heavy Vehicle Share:</span>
                    <b style="color: {THEME['text_main']}; font-size: 13px; float: right;">
                        {((buses_cum + trucks_cum) / max(cumulative_unique_count, 1) * 100):.1f}%
                    </b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        labels = ["Cars", "Two-Wheelers", "Buses", "Trucks"]
        values = [cars_cum, bikes_cum, buses_cum, trucks_cum]
        colors = [
            CATEGORY_COLORS["cars"],
            CATEGORY_COLORS["two_wheelers"],
            CATEGORY_COLORS["buses"],
            CATEGORY_COLORS["trucks"],
        ]

        if sum(values) == 0:
            values = [1, 0, 0, 0]
            labels = ["Awaiting Detections", "", "", ""]

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.6,
                    marker=dict(colors=colors, line=dict(color=THEME["card_bg"], width=2)),
                    textinfo="percent+label" if sum(values) > 0 else "none",
                    hoverinfo="label+value+percent",
                )
            ]
        )
        fig.update_layout(
            height=180,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            font=dict(color=THEME["text_muted"], size=12),
        )
        st.plotly_chart(fig, use_container_width=True, key=f"donut_chart_{cumulative_unique_count}_{current_count}")

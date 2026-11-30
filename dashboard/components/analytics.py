"""Traffic Analytics, Comparison Charts, and CSV Export component."""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import Dict, Any

from dashboard.config import THEME, CATEGORY_COLORS, STATUS_COLORS
from dashboard.utils.traffic_processor import format_history_dataframe, export_traffic_data_to_csv


def render_analytics_section(report: Dict[str, Any]):
    """Render historical analytics, lane comparison charts, and CSV report download."""
    st.markdown(
        f"""
        <div style="background-color: {THEME['card_bg']}; padding: 18px 24px; border-radius: 12px;
                    border: 1px solid {THEME['card_border']}; margin-top: 15px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h3 style="color: {THEME['text_main']}; margin: 0; font-size: 18px; font-weight: 700;">
                        📊 Traffic Analytics, Audit & Data Export
                    </h3>
                    <p style="color: {THEME['text_muted']}; margin: 4px 0 0 0; font-size: 13px;">
                        Deep-dive metrics, historical interval distribution, and CSV generation
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    history = report.get("history", [])
    df_history = format_history_dataframe(history)

    if df_history.empty:
        st.info("ℹ️ No historical intervals currently loaded in this report session.")
        return

    # 1. Row: Category Composition Over Time & Directional Split
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        # Stacked bar chart of vehicle categories across minute intervals
        fig_cat = go.Figure()
        fig_cat.add_trace(go.Bar(
            x=df_history["minute_index"], y=df_history["cars"], name="Cars", marker_color=CATEGORY_COLORS["cars"]
        ))
        fig_cat.add_trace(go.Bar(
            x=df_history["minute_index"], y=df_history["two_wheelers"], name="Two-Wheelers", marker_color=CATEGORY_COLORS["two_wheelers"]
        ))
        fig_cat.add_trace(go.Bar(
            x=df_history["minute_index"], y=df_history["buses"], name="Buses", marker_color=CATEGORY_COLORS["buses"]
        ))
        fig_cat.add_trace(go.Bar(
            x=df_history["minute_index"], y=df_history["trucks"], name="Trucks", marker_color=CATEGORY_COLORS["trucks"]
        ))

        fig_cat.update_layout(
            barmode="stack",
            title="Vehicle Category Distribution per Interval",
            xaxis=dict(title="Minute Interval", color=THEME["text_muted"], gridcolor="#1E293B"),
            yaxis=dict(title="Vehicles Counted", color=THEME["text_muted"], gridcolor="#1E293B"),
            paper_bgcolor=THEME["card_bg"],
            plot_bgcolor="#0A0F1D",
            font=dict(color=THEME["text_main"], size=11),
            legend=dict(orientation="h", y=1.12, font=dict(color=THEME["text_main"])),
            height=300,
            margin=dict(l=30, r=20, t=50, b=30),
        )
        st.plotly_chart(fig_cat, use_container_width=True, key="analytics_cat_bar")

    with col_chart2:
        # Directional or Lane comparison if available in columns
        dir_cols = [c for c in df_history.columns if c.endswith("_total")]
        if dir_cols:
            fig_dir = go.Figure()
            for dc in dir_cols:
                clean_name = dc.replace("_total", "").replace("_", " ").title()
                fig_dir.add_trace(go.Scatter(
                    x=df_history["minute_index"],
                    y=df_history[dc],
                    mode="lines+markers",
                    name=clean_name,
                    line=dict(width=2.5),
                ))

            fig_dir.update_layout(
                title="Directional / Lane-wise Volume Tracking",
                xaxis=dict(title="Minute Interval", color=THEME["text_muted"], gridcolor="#1E293B"),
                yaxis=dict(title="Crossings in Window", color=THEME["text_muted"], gridcolor="#1E293B"),
                paper_bgcolor=THEME["card_bg"],
                plot_bgcolor="#0A0F1D",
                font=dict(color=THEME["text_main"], size=11),
                legend=dict(orientation="h", y=1.12, font=dict(color=THEME["text_main"])),
                height=300,
                margin=dict(l=30, r=20, t=50, b=30),
            )
            st.plotly_chart(fig_dir, use_container_width=True, key="analytics_lane_line")
        else:
            # Fallback to total flow line
            fig_flow = px.line(
                df_history,
                x="minute_index",
                y="flow_per_minute",
                title="Overall Traffic Flow Rate (veh/min)",
                labels={"minute_index": "Minute", "flow_per_minute": "Flow (veh/min)"},
            )
            fig_flow.update_layout(
                paper_bgcolor=THEME["card_bg"],
                plot_bgcolor="#0A0F1D",
                font=dict(color=THEME["text_main"]),
                height=300,
            )
            st.plotly_chart(fig_flow, use_container_width=True, key="analytics_flow_fallback")

    # 2. Historical Intervals Table & CSV Download Action
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    c_tbl, c_dl = st.columns([3, 1])

    with c_tbl:
        st.markdown(f"<h4 style='color: {THEME['text_main']}; margin: 0 0 10px 0;'>Detailed Interval Records</h4>", unsafe_allow_html=True)
    with c_dl:
        csv_bytes = df_history.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download CSV Report",
            data=csv_bytes,
            file_name="trafficvision_analytics_report.csv",
            mime="text/csv",
            use_container_width=True,
            type="primary",
        )

    # Render formatted DataFrame table
    st.dataframe(
        df_history[[
            "minute_index", "video_time", "total_flow", "flow_per_minute",
            "congestion_level", "cars", "two_wheelers", "buses", "trucks"
        ]],
        use_container_width=True,
        hide_index=True,
    )

    # 3. Data Quality & Diagnostic Audit Drawer
    quality = report.get("data_quality", {})
    if quality:
        with st.expander("🛡️ Data Quality & Audit Metadata"):
            q1, q2, q3, q4 = st.columns(4)
            with q1:
                st.metric("Records Processed", quality.get("records_read", len(df_history)))
            with q2:
                st.metric("Entries Accepted", quality.get("entries_accepted", len(df_history)))
            with q3:
                st.metric("Missing Intervals", quality.get("missing_intervals", 0))
            with q4:
                st.metric("Audit Status", quality.get("status", "ok").upper())

            warnings = quality.get("warnings", [])
            if warnings:
                st.warning(f"Quality Warnings: {', '.join(warnings)}")
            else:
                st.success("No anomalies, corrupted records, or counter resets detected in the data stream.")

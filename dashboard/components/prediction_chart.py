"""Component for Traffic Flow Prediction using SARIMA."""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from typing import Dict, Any, Optional, List

from dashboard.config import THEME, STATUS_COLORS
from dashboard.utils.traffic_processor import format_history_dataframe
from dashboard.utils.sarima_forecaster import fit_sarima_forecast


def render_prediction_section(
    report: Dict[str, Any],
    historical_sarima_report: Optional[Dict[str, Any]] = None,
    threshold_overrides: Optional[Dict[str, float]] = None,
):
    """Render SARIMA-based multi-horizon forecasting panel and interactive charts."""
    st.markdown(
        f"""
        <div style="background-color: {THEME['card_bg']}; padding: 18px 24px; border-radius: 12px;
                    border: 1px solid {THEME['card_border']}; margin-top: 15px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h3 style="color: {THEME['text_main']}; margin: 0; font-size: 18px; font-weight: 700;">
                        📈 SARIMA Traffic Flow Forecasting (5, 10 & 15 Min Horizons)
                    </h3>
                    <p style="color: {THEME['text_muted']}; margin: 4px 0 0 0; font-size: 13px;">
                        Autoregressive Integrated Moving Average (SARIMAX) statistical forecasting with 95% confidence bounds
                    </p>
                </div>
                <div>
                    <span style="font-size: 12px; color: {THEME['text_muted']};">Forecaster:</span>
                    <span style="background: #0C4A6E; color: #38BDF8; border: 1px solid #0284C7; padding: 4px 12px; border-radius: 12px; font-size: 12px; font-weight: 700;">
                        SARIMA (1, 0, 1)
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    is_synthetic = "SYNTHETIC" in str(report.get("data_source", {}).get("label", "")).upper()
    if is_synthetic:
        st.warning(
            "⚠️ **SYNTHETIC DEMO DATASET ACTIVE**: This forecast is running on generated demonstration traffic "
            "to show time-series behavior. These numbers are NOT real video detections.",
            icon="🧪",
        )

    history = report.get("history", [])
    history_df = format_history_dataframe(history)

    # Extract flow series from history
    flow_series: List[float] = []
    if not history_df.empty:
        flow_series = history_df["flow_per_minute"].tolist()

    # Fit SARIMA Model consistently
    sarima_res = fit_sarima_forecast(
        flow_series=flow_series,
        horizons=(5, 10, 15),
        interval_minutes=report.get("interval_minutes", 1),
        lanes=report.get("classification", {}).get("lanes", 4),
        order=(1, 0, 1),
        threshold_overrides=threshold_overrides,
    )

    horizons = sarima_res.get("horizons", {})
    pred_status = sarima_res.get("status", "unknown")
    pred_message = sarima_res.get("message", "")

    # 1. Horizon KPI Cards
    col1, col2, col3, col4 = st.columns([1, 1, 1, 1.2])

    h5 = horizons.get("next_5_minutes", {})
    h10 = horizons.get("next_10_minutes", {})
    h15 = horizons.get("next_15_minutes", {})

    with col1:
        _render_horizon_card("5 Min SARIMA Forecast", h5)
    with col2:
        _render_horizon_card("10 Min SARIMA Forecast", h10)
    with col3:
        _render_horizon_card("15 Min SARIMA Forecast", h15)
    with col4:
        st.markdown(
            f"""
            <div style="background-color: #0E1726; border-radius: 10px; padding: 14px 18px;
                        border: 1px solid {THEME['card_border']}; height: 100%;">
                <div style="color: {THEME['text_muted']}; font-size: 12px; font-weight: 600; text-transform: uppercase;">
                    SARIMA Model Specs
                </div>
                <div style="color: {THEME['accent_cyan']}; font-size: 15px; font-weight: 700; margin-top: 4px;">
                    Order: (p=1, d=0, q=1)
                </div>
                <div style="color: {THEME['text_muted']}; font-size: 12px; margin-top: 4px; line-height: 1.3;">
                    {pred_message if pred_message else f'Status: {pred_status}'}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

    # 2. Interactive Time-Series Plot (Past Observations vs SARIMA Forecast)
    if history_df.empty or len(history_df) < 2:
        st.info(
            f"ℹ️ Prediction chart requires at least 2 historical intervals. "
            f"Currently {len(history_df)} intervals available. "
            f"(SARIMA model status: `{pred_status}`)."
        )
        return

    fig = go.Figure()

    # Historical Series (Solid Cyan Line)
    fig.add_trace(
        go.Scatter(
            x=history_df["minute_index"],
            y=history_df["flow_per_minute"],
            mode="lines+markers",
            name="Observed Flow (veh/min)",
            line=dict(color=THEME["accent_cyan"], width=3),
            marker=dict(size=7, color=THEME["accent_cyan"]),
            hovertemplate="Minute %{x}: <b>%{y:.1f}</b> veh/min<extra>Observed</extra>",
        )
    )

    # Forecast Points & Confidence Intervals
    last_hist_idx = int(history_df["minute_index"].max())
    last_hist_val = float(history_df["flow_per_minute"].iloc[-1])

    future_x = [last_hist_idx]
    future_y = [last_hist_val]
    ci_lower = [last_hist_val]
    ci_upper = [last_hist_val]
    hover_texts = ["Baseline Observation"]

    for h_data in [h5, h10, h15]:
        mins = h_data.get("minutes")
        pred_val = h_data.get("predicted_vehicle_flow")
        ci = h_data.get("confidence_interval_95", {})
        if mins is not None and pred_val is not None:
            step_x = last_hist_idx + (mins // report.get("interval_minutes", 1))
            future_x.append(step_x)
            future_y.append(pred_val)
            ci_lower.append(ci.get("lower", pred_val * 0.85))
            ci_upper.append(ci.get("upper", pred_val * 1.15))
            hover_texts.append(
                f"+{mins}m SARIMA: {pred_val:.1f} veh/min [{ci.get('lower',0):.1f} - {ci.get('upper',0):.1f}] ({h_data.get('predicted_level')})"
            )

    if len(future_x) > 1:
        # Shaded 95% Confidence Interval Band
        fig.add_trace(
            go.Scatter(
                x=future_x + future_x[::-1],
                y=ci_upper + ci_lower[::-1],
                fill="toself",
                fillcolor="rgba(245, 158, 11, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                showlegend=True,
                name="95% Confidence Interval",
            )
        )

        # SARIMA Forecast Line
        fig.add_trace(
            go.Scatter(
                x=future_x,
                y=future_y,
                mode="lines+markers",
                name="SARIMA Forecast",
                line=dict(color=THEME["color_moderate"], width=3, dash="dash"),
                marker=dict(size=9, symbol="diamond", color=THEME["color_moderate"]),
                text=hover_texts,
                hoverinfo="text",
            )
        )

    # Threshold horizontal reference lines
    thresholds = report.get("classification", {}).get("thresholds_vehicles_per_minute", {})
    free_up_to = thresholds.get("FREE_up_to", 20.0)
    mod_up_to = thresholds.get("MODERATE_up_to", 40.0)

    fig.add_hline(
        y=free_up_to,
        line_dash="dot",
        line_color=THEME["color_free"],
        annotation_text="Free Limit",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=mod_up_to,
        line_dash="dot",
        line_color=THEME["color_heavy"],
        annotation_text="Heavy Threshold",
        annotation_position="top right",
    )

    fig.update_layout(
        title="Traffic Flow Progression & SARIMA Multi-Horizon Forecast",
        xaxis=dict(
            title="Timeline (Minutes)",
            gridcolor="#1E293B",
            zerolinecolor="#1E293B",
            color=THEME["text_muted"],
        ),
        yaxis=dict(
            title="Flow Rate (vehicles / minute)",
            gridcolor="#1E293B",
            zerolinecolor="#1E293B",
            color=THEME["text_muted"],
        ),
        paper_bgcolor=THEME["card_bg"],
        plot_bgcolor="#0A0F1D",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=THEME["text_main"]),
        ),
        margin=dict(l=40, r=40, t=50, b=40),
        height=340,
    )

    st.plotly_chart(fig, use_container_width=True, key=f"sarima_chart_{last_hist_idx}")

    # 3. Optional Historical SARIMA Deep-Dive Expandable
    if historical_sarima_report:
        with st.expander("📊 Long-Range Hourly SARIMA Model (Metro Interstate Dataset)"):
            st.markdown(
                """
                **Context**: Member 3 implements an hourly SARIMA $(1,0,1) \times (1,0,1)_{24}$ model
                trained on the historical Metro Interstate highway traffic volume dataset.
                """
            )
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                st.metric("Training Observations", f"{historical_sarima_report.get('training_observations', 0):,}")
            with sc2:
                forecast_info = historical_sarima_report.get("forecast", {})
                st.metric("Next-Hour Forecast Volume", f"{forecast_info.get('predicted_traffic_volume', 0)} veh/hr")
            with sc3:
                ci = forecast_info.get("confidence_interval_95", {})
                st.metric("95% Conf. Interval", f"[{ci.get('lower', 0)} - {ci.get('upper', 0)}]")

            st.caption(
                f"Evaluation: Walk-Forward MAE = {historical_sarima_report.get('evaluation', {}).get('sarima_mae', 'N/A')} "
                f"(Baseline MAE: {historical_sarima_report.get('evaluation', {}).get('baseline_mae', 'N/A')}). "
                f"Note: {historical_sarima_report.get('disclaimer', '')}"
            )


def _render_horizon_card(title: str, h_data: Dict[str, Any]):
    """Helper to render one forecast horizon metric card."""
    flow = h_data.get("predicted_vehicle_flow")
    level = h_data.get("predicted_level", "UNKNOWN")
    vehicles = h_data.get("predicted_vehicles_in_window")
    ci = h_data.get("confidence_interval_95", {})
    color = STATUS_COLORS.get(level, THEME["color_unknown"])

    val_display = f"{flow:.1f} <span style='font-size:13px;'>veh/min</span>" if flow is not None else "N/A"
    window_display = f"Est. ~{int(vehicles)} vehicles" if vehicles is not None else "Insufficient Data"
    ci_display = f"CI: [{ci.get('lower',0):.1f} - {ci.get('upper',0):.1f}]" if ci else ""

    st.markdown(
        f"""
        <div style="background-color: #0E1726; border-radius: 10px; padding: 14px 18px;
                    border: 1px solid {THEME['card_border']}; border-top: 3px solid {color};">
            <div style="color: {THEME['text_muted']}; font-size: 12px; font-weight: 600; text-transform: uppercase;">
                {title}
            </div>
            <div style="color: {THEME['text_main']}; font-size: 24px; font-weight: 700; margin-top: 4px;">
                {val_display}
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 6px;">
                <span style="background-color: {color}22; color: {color}; border: 1px solid {color}55;
                             padding: 2px 8px; border-radius: 8px; font-size: 11px; font-weight: 700;">
                    {level}
                </span>
                <span style="color: {THEME['text_muted']}; font-size: 11px;">
                    {window_display}
                </span>
            </div>
            <div style="color: {THEME['text_muted']}; font-size: 10px; margin-top: 4px;">
                {ci_display}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

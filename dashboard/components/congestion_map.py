"""Rule-based Lane Congestion Visualization component."""

import streamlit as st
from typing import Dict, Any, Optional

from dashboard.config import THEME, STATUS_COLORS, LANE_DISPLAY_NAMES
from congestion_prediction.congestion_classifier import get_thresholds


def render_lane_congestion_map(
    lane_dynamics: Dict[str, Dict[str, Any]],
    overall_level: str = "UNKNOWN",
    overall_flow: float = 0.0,
    threshold_overrides: Optional[Dict[str, float]] = None,
):
    """Render horizontal lane strips showing current vehicle count, flow, and congestion status."""
    thresholds = get_thresholds(lanes=1, overrides=threshold_overrides)
    free_limit = thresholds["free_max"]
    mod_limit = thresholds["moderate_max"]

    st.markdown(
        f"""
        <div style="background-color: {THEME['card_bg']}; padding: 18px 24px; border-radius: 12px;
                    border: 1px solid {THEME['card_border']}; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px;">
                <div>
                    <h3 style="color: {THEME['text_main']}; margin: 0; font-size: 18px; font-weight: 700;">
                        🛣️ Real-Time Lane Congestion Map (Current Vehicle Occupancy)
                    </h3>
                    <p style="color: {THEME['text_muted']}; margin: 4px 0 0 0; font-size: 13px;">
                        Dynamic lane occupancy based on currently tracked vehicles.
                        Thresholds per lane: <b>Free &le; {free_limit:.0f}</b> | <b>Moderate &le; {mod_limit:.0f}</b> | <b>Heavy &gt; {mod_limit:.0f}</b> veh/min
                    </p>
                </div>
                <div style="text-align: right;">
                    <span style="font-size: 12px; color: {THEME['text_muted']}; text-transform: uppercase;">Overall Status:</span><br>
                    <span style="font-size: 18px; font-weight: 800; color: {STATUS_COLORS.get(overall_level, THEME['color_unknown'])};">
                        {overall_level} ({overall_flow:.1f} veh/min)
                    </span>
                </div>
            </div>
        """,
        unsafe_allow_html=True,
    )

    lanes_to_show = lane_dynamics if lane_dynamics else {
        "lane_1": {"current_count": 0, "flow_per_minute": 0.0, "congestion_level": "UNKNOWN"},
        "lane_2": {"current_count": 0, "flow_per_minute": 0.0, "congestion_level": "UNKNOWN"},
        "lane_3": {"current_count": 0, "flow_per_minute": 0.0, "congestion_level": "UNKNOWN"},
        "lane_4": {"current_count": 0, "flow_per_minute": 0.0, "congestion_level": "UNKNOWN"},
    }

    # Render each lane horizontally
    for lane_key, data in lanes_to_show.items():
        name = LANE_DISPLAY_NAMES.get(lane_key, lane_key.replace("_", " ").title())
        count = data.get("current_count", data.get("count", 0))
        flow = data.get("flow_per_minute", 0.0)
        level = data.get("congestion_level", "UNKNOWN")
        color = STATUS_COLORS.get(level, THEME["color_unknown"])

        # Visual progress width based on current flow
        progress_pct = min(100.0, (flow / max(mod_limit * 1.5, 1.0)) * 100.0)

        st.markdown(
            f"""
            <div style="background-color: #0E1626; border-radius: 8px; padding: 12px 18px; margin-bottom: 10px;
                        border-left: 6px solid {color}; border-top: 1px solid #1E293B; border-right: 1px solid #1E293B; border-bottom: 1px solid #1E293B;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <div>
                        <span style="color: {THEME['text_main']}; font-weight: 600; font-size: 15px;">
                            {name}
                        </span>
                        <span style="background-color: {color}22; color: {color}; border: 1px solid {color}55;
                                     padding: 2px 10px; border-radius: 12px; font-size: 12px; font-weight: 700; margin-left: 10px;">
                            {level}
                        </span>
                    </div>
                    <div style="text-align: right;">
                        <span style="color: {THEME['text_muted']}; font-size: 13px;">Current Vehicles in Lane:</span>
                        <b style="color: {THEME['text_main']}; font-size: 16px; margin-left: 4px;">{count}</b>
                        <span style="color: {THEME['text_muted']}; font-size: 13px; margin-left: 14px;">Est. Flow:</span>
                        <b style="color: {THEME['accent_cyan']}; font-size: 15px; margin-left: 4px;">{flow:.1f} veh/min</b>
                    </div>
                </div>
                <!-- Visual road strip with lane occupancy indicator -->
                <div style="background-color: #1A2438; height: 10px; border-radius: 5px; overflow: hidden; position: relative;">
                    <div style="background: linear-gradient(90deg, {color}88, {color}); height: 100%; width: {max(progress_pct, 4.0)}%; border-radius: 5px; transition: width 0.3s ease;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
            <div style="margin-top: 8px; font-size: 12px; color: {THEME['text_muted']}; font-style: italic;">
                ⚠️ Note: Lane status updates in real-time from active vehicle coordinates. This represents immediate lane occupancy, not cumulative session totals.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

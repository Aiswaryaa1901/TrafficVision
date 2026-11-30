"""TrafficVision Dashboard - Modern Smart Traffic Monitoring & Intelligence Platform.

Developed for Member 4 integration, connecting:
- Member 1: vehicle_detection (YOLO11n)
- Member 2: vehicle_counting (Tracking-based persistent counter)
- Member 3: congestion_prediction (Flow Classification & SARIMA Forecasting)
- Conversational AI: Gemini 1.5 Flash Chatbot with Rule-Based Fallback
"""

import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.config import THEME, STATUS_COLORS
from dashboard.utils.data_loader import (
    get_default_traffic_report,
    get_historical_sarima_report,
    get_synthetic_traffic_report,
)
from dashboard.utils.sarima_forecaster import fit_sarima_forecast
from dashboard.utils.traffic_processor import format_history_dataframe
from dashboard.components.live_counts import render_live_counts
from dashboard.components.congestion_map import render_lane_congestion_map
from dashboard.components.prediction_chart import render_prediction_section
from dashboard.components.advisory import render_advisory_section
from dashboard.components.analytics import render_analytics_section
from dashboard.components.live_video import render_video_monitor
from dashboard.components.chatbot import render_chatbot_interface


# --------------------------------------------------------------------------- #
# Page Setup & Dark Theme Injection
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="TrafficVision | Smart Traffic Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {THEME['bg_dark']};
            color: {THEME['text_main']};
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #080D1A !important;
            border-right: 1px solid {THEME['card_border']};
        }}
        button[kind="primary"] {{
            background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%) !important;
            border: 1px solid #38BDF8 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
        }}
        button[kind="secondary"] {{
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
            color: #E2E8F0 !important;
            border-radius: 8px !important;
        }}
        h1, h2, h3, h4 {{
            color: {THEME['text_main']} !important;
            font-weight: 700;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background-color: #0E1626;
            padding: 6px;
            border-radius: 10px;
            border: 1px solid #1E293B;
        }}
        .stTabs [data-baseweb="tab"] {{
            color: {THEME['text_muted']};
            border-radius: 6px;
            padding: 8px 16px;
            font-weight: 600;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: #1E2D4A !important;
            color: {THEME['accent_cyan']} !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# State Initialization
# --------------------------------------------------------------------------- #
if "live_telemetry" not in st.session_state:
    st.session_state.live_telemetry = None


def on_telemetry_update(telemetry: dict):
    """Callback for live video streaming updates."""
    st.session_state.live_telemetry = telemetry


# --------------------------------------------------------------------------- #
# Sidebar Navigation & Operational Settings
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(
        f"""
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 20px;">
            <div style="background: linear-gradient(135deg, #0EA5E9, #0284C7); width: 42px; height: 42px;
                        border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 22px;">
                🚦
            </div>
            <div>
                <div style="font-size: 20px; font-weight: 800; letter-spacing: 0.5px; color: {THEME['text_main']};">
                    TrafficVision
                </div>
                <div style="font-size: 11px; color: {THEME['accent_cyan']}; font-weight: 600; text-transform: uppercase;">
                    Smart City Intelligence
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Navigation Mode:",
        [
            "📊 Executive Traffic Analytics",
            "📹 Live Video Surveillance",
            "💬 Conversational AI Assistant",
            "🧪 Synthetic Scenario Simulation",
        ],
        index=0,
    )

    st.markdown("<hr style='border: 1px solid #1E293B; margin: 18px 0;'>", unsafe_allow_html=True)
    st.markdown("<h4 style='font-size: 13px; text-transform: uppercase; color: #94A3B8;'>Parameters</h4>", unsafe_allow_html=True)

    free_thresh = st.slider("Free Flow Limit (veh/min/lane)", 5.0, 20.0, 10.0, 1.0)
    mod_thresh = st.slider("Moderate Flow Limit (veh/min/lane)", 15.0, 35.0, 20.0, 1.0)
    use_pcu = st.checkbox("Enable PCU Weighting", value=False, help="Weights buses/trucks as 3.0 and bikes as 0.5 PCU")

    st.markdown("<hr style='border: 1px solid #1E293B; margin: 18px 0;'>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div style="font-size: 12px; color: {THEME['text_muted']};">
            <b>Pipeline Components:</b><br>
            • Detector: <span style="color:#38BDF8">YOLO11n (COCO)</span><br>
            • Counting: <span style="color:#38BDF8">Tracking-Based (Unique IDs)</span><br>
            • Lanes: <span style="color:#38BDF8">Real-time Lane Occupancy</span><br>
            • Forecaster: <span style="color:#38BDF8">SARIMA (1, 0, 1)</span><br>
            • AI Chatbot: <span style="color:#38BDF8">Gemini 1.5 Flash / NLP Fallback</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Main Application Content
# --------------------------------------------------------------------------- #
now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
st.markdown(
    f"""
    <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 22px;">
        <div>
            <h1 style="margin: 0; font-size: 28px; font-weight: 800; color: {THEME['text_main']};">
                Smart Traffic Monitoring & Congestion Control
            </h1>
            <p style="margin: 4px 0 0 0; color: {THEME['text_muted']}; font-size: 14px;">
                Unified Surveillance, Tracking-Based Counting, SARIMA Forecasting & AI Operations Assistant
            </p>
        </div>
        <div style="text-align: right; background: {THEME['card_bg']}; padding: 8px 16px; border-radius: 8px; border: 1px solid {THEME['card_border']};">
            <span style="font-size: 12px; color: {THEME['text_muted']};">System Clock:</span>
            <b style="font-size: 13px; color: {THEME['accent_cyan']}; margin-left: 6px;">{now_str}</b>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Load underlying reports for context
default_report = get_default_traffic_report()
sarima_report = get_historical_sarima_report()

history_df = format_history_dataframe(default_report.get("history", []))
flow_series = history_df["flow_per_minute"].tolist() if not history_df.empty else []

sarima_live_info = fit_sarima_forecast(
    flow_series=flow_series,
    horizons=(5, 10, 15),
    interval_minutes=default_report.get("interval_minutes", 1),
    lanes=4,
    order=(1, 0, 1),
    threshold_overrides={"free_max_per_lane": free_thresh, "moderate_max_per_lane": mod_thresh},
)

# --------------------------------------------------------------------------- #
# MODE 1: LIVE VIDEO SURVEILLANCE
# --------------------------------------------------------------------------- #
if mode == "📹 Live Video Surveillance":
    tab_stream, tab_insights = st.tabs(["🎥 Video Stream & Active Tracking", "📋 Live Metrics & Congestion Map"])

    with tab_stream:
        render_video_monitor(on_telemetry_update=on_telemetry_update)

    with tab_insights:
        telem = st.session_state.live_telemetry
        if telem:
            render_live_counts(
                current_count=telem.get("current_vehicles_count", 0),
                cumulative_unique_count=telem.get("cumulative_unique_count", 0),
                cumulative_categories=telem.get("cumulative_categories", {}),
                current_categories=telem.get("current_categories", {}),
                overall_flow=telem.get("overall_flow_per_min", 0.0),
                congestion_level=telem.get("overall_congestion_level", "UNKNOWN"),
            )
            render_lane_congestion_map(
                lane_dynamics=telem.get("lane_dynamics", {}),
                overall_level=telem.get("overall_congestion_level", "UNKNOWN"),
                overall_flow=telem.get("overall_flow_per_min", 0.0),
                threshold_overrides={"free_max_per_lane": free_thresh, "moderate_max_per_lane": mod_thresh},
            )
        else:
            st.info("ℹ️ Start the video stream on the 'Video Stream & Active Tracking' tab to view live metrics.")

# --------------------------------------------------------------------------- #
# MODE 2: EXECUTIVE TRAFFIC ANALYTICS (DEFAULT & COMPREHENSIVE)
# --------------------------------------------------------------------------- #
elif mode == "📊 Executive Traffic Analytics":
    latest = default_report.get("latest") or {}
    latest_flow_dict = latest.get("vehicle_flow") or {}
    current_count = latest_flow_dict.get("total", 0)

    history = default_report.get("history", [])
    cumulative_total = sum((item.get("vehicle_flow", {}).get("total", 0) for item in history), 0)
    if cumulative_total == 0:
        cumulative_total = current_count

    overall_level = latest.get("congestion", {}).get("level", "UNKNOWN")
    overall_flow = latest.get("flow_per_minute", 0.0)

    cum_cat_totals = {
        "cars": sum((h.get("vehicle_flow", {}).get("cars", 0) for h in history), 0),
        "buses": sum((h.get("vehicle_flow", {}).get("buses", 0) for h in history), 0),
        "trucks": sum((h.get("vehicle_flow", {}).get("trucks", 0) for h in history), 0),
        "two_wheelers": sum((h.get("vehicle_flow", {}).get("two_wheelers", 0) for h in history), 0),
    }

    cur_cat_totals = {
        "cars": latest_flow_dict.get("cars", 0),
        "buses": latest_flow_dict.get("buses", 0),
        "trucks": latest_flow_dict.get("trucks", 0),
        "two_wheelers": latest_flow_dict.get("two_wheelers", 0),
    }

    latest_lanes = latest.get("lanes", {})
    lane_dynamics = {}
    for lname, linfo in latest_lanes.items():
        lane_dynamics[lname] = {
            "current_count": linfo.get("vehicle_flow", {}).get("total", 0),
            "flow_per_minute": linfo.get("flow_per_minute", 0.0),
            "congestion_level": linfo.get("level", "UNKNOWN"),
            "categories": linfo.get("vehicle_flow", {}),
        }

    # 1. Feature 2: Live Vehicle Counts (Current vs Cumulative Unique)
    render_live_counts(
        current_count=current_count,
        cumulative_unique_count=cumulative_total,
        cumulative_categories=cum_cat_totals,
        current_categories=cur_cat_totals,
        overall_flow=overall_flow,
        congestion_level=overall_level,
    )

    # 2. Feature 3: Lane-Wise Congestion Map
    render_lane_congestion_map(
        lane_dynamics=lane_dynamics,
        overall_level=overall_level,
        overall_flow=overall_flow,
        threshold_overrides={"free_max_per_lane": free_thresh, "moderate_max_per_lane": mod_thresh},
    )

    # 3. Feature 4: Traffic Prediction (Consistently SARIMA)
    render_prediction_section(
        report=default_report,
        historical_sarima_report=sarima_report,
        threshold_overrides={"free_max_per_lane": free_thresh, "moderate_max_per_lane": mod_thresh},
    )

    # 4. Feature 5: AI-Generated Traffic Advisory
    render_advisory_section(
        overall_level=overall_level,
        overall_flow=overall_flow,
        lane_dynamics=lane_dynamics,
        horizons=sarima_live_info.get("horizons", {}),
    )

    # 5. Feature 6: Analytics & CSV Report
    render_analytics_section(default_report)

# --------------------------------------------------------------------------- #
# MODE 3: CONVERSATIONAL AI CHATBOT
# --------------------------------------------------------------------------- #
elif mode == "💬 Conversational AI Assistant":
    # Prepare comprehensive live or default context
    telem = st.session_state.live_telemetry

    if telem:
        chat_context = {
            "current_vehicles_count": telem.get("current_vehicles_count", 0),
            "cumulative_unique_count": telem.get("cumulative_unique_count", 0),
            "overall_congestion_level": telem.get("overall_congestion_level", "UNKNOWN"),
            "overall_flow_per_min": telem.get("overall_flow_per_min", 0.0),
            "cumulative_categories": telem.get("cumulative_categories", {}),
            "current_categories": telem.get("current_categories", {}),
            "lane_dynamics": telem.get("lane_dynamics", {}),
            "sarima_info": sarima_live_info,
            "is_synthetic": False,
        }
    else:
        latest = default_report.get("latest") or {}
        flow_d = latest.get("vehicle_flow") or {}
        history = default_report.get("history", [])
        cum_total = sum((item.get("vehicle_flow", {}).get("total", 0) for item in history), 0)

        cum_cats = {
            "cars": sum((h.get("vehicle_flow", {}).get("cars", 0) for h in history), 0),
            "buses": sum((h.get("vehicle_flow", {}).get("buses", 0) for h in history), 0),
            "trucks": sum((h.get("vehicle_flow", {}).get("trucks", 0) for h in history), 0),
            "two_wheelers": sum((h.get("vehicle_flow", {}).get("two_wheelers", 0) for h in history), 0),
        }

        latest_lanes = latest.get("lanes", {})
        l_dynamics = {}
        for lname, linfo in latest_lanes.items():
            l_dynamics[lname] = {
                "current_count": linfo.get("vehicle_flow", {}).get("total", 0),
                "flow_per_minute": linfo.get("flow_per_minute", 0.0),
                "congestion_level": linfo.get("level", "UNKNOWN"),
            }

        chat_context = {
            "current_vehicles_count": flow_d.get("total", 0),
            "cumulative_unique_count": cum_total if cum_total > 0 else flow_d.get("total", 0),
            "overall_congestion_level": latest.get("congestion", {}).get("level", "UNKNOWN"),
            "overall_flow_per_min": latest.get("flow_per_minute", 0.0),
            "cumulative_categories": cum_cats,
            "current_categories": flow_d,
            "lane_dynamics": l_dynamics,
            "sarima_info": sarima_live_info,
            "is_synthetic": False,
        }

    render_chatbot_interface(context=chat_context)

# --------------------------------------------------------------------------- #
# MODE 4: SYNTHETIC SCENARIO SIMULATION
# --------------------------------------------------------------------------- #
elif mode == "🧪 Synthetic Scenario Simulation":
    st.markdown(
        """
        ### 🧪 Synthetic High-Volume Traffic Playground
        This simulation uses Member 3's `congestion_prediction.synthetic` generator to produce a
        deterministic 60-minute sinusoidal traffic curve across 4 lanes. It demonstrates how
        SARIMA (1,0,1) forecasting and congestion classification react to heavy wave patterns.
        """
    )
    sc_col1, sc_col2 = st.columns([1, 2])
    with sc_col1:
        sim_minutes = st.slider("Simulation Duration (Minutes)", 30, 120, 60, 10)
        sim_lanes = st.selectbox("Number of Lanes", [2, 4], index=1)
        st.button("🔄 Generate Scenario", type="primary")

    synthetic_report = get_synthetic_traffic_report(minutes=sim_minutes, lanes=sim_lanes)
    s_latest = synthetic_report.get("latest") or {}
    s_overall_level = s_latest.get("congestion", {}).get("level", "UNKNOWN")
    s_overall_flow = s_latest.get("flow_per_minute", 0.0)

    # Render complete dashboard for synthetic scenario using SARIMA
    render_prediction_section(
        report=synthetic_report,
        threshold_overrides={"free_max_per_lane": free_thresh, "moderate_max_per_lane": mod_thresh},
    )
    render_advisory_section(
        overall_level=s_overall_level,
        overall_flow=s_overall_flow,
        lane_dynamics={
            lname: {
                "current_count": linfo.get("vehicle_flow", {}).get("total", 0),
                "flow_per_minute": linfo.get("flow_per_minute", 0.0),
                "congestion_level": linfo.get("level", "UNKNOWN"),
            }
            for lname, linfo in s_latest.get("lanes", {}).items()
        },
        horizons=sarima_live_info.get("horizons", {}),
    )
    render_analytics_section(synthetic_report)

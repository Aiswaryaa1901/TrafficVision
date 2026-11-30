"""TrafficVision Conversational AI Assistant Chatbot Component.

Allows operators to ask natural language questions about current vehicle counts,
lane congestion, SARIMA predictions, and heavy vehicle distribution.
Supports Gemini 1.5 Flash API with a comprehensive rule-based fallback.
"""

from __future__ import annotations

import os
import requests
import streamlit as st
from typing import Dict, Any, List, Optional

from dashboard.config import THEME, STATUS_COLORS


def generate_rule_based_chat_response(
    query: str,
    context: Dict[str, Any],
) -> str:
    """Intelligent fallback NLP parser answering queries accurately from dashboard data."""
    q = query.lower().strip()

    current_count = context.get("current_vehicles_count", 0)
    cumulative_count = context.get("cumulative_unique_count", 0)
    overall_level = context.get("overall_congestion_level", "UNKNOWN")
    overall_flow = context.get("overall_flow_per_min", 0.0)
    cum_categories = context.get("cumulative_categories", {})
    cur_categories = context.get("current_categories", {})
    lane_dynamics = context.get("lane_dynamics", {})
    sarima_info = context.get("sarima_info", {})
    is_synthetic = context.get("is_synthetic", False)

    cars = cum_categories.get("cars", 0)
    bikes = cum_categories.get("two_wheelers", 0)
    buses = cum_categories.get("buses", 0)
    trucks = cum_categories.get("trucks", 0)
    heavy_total = buses + trucks

    prefix = "⚠️ *[Running in Synthetic Simulation Mode]*\n\n" if is_synthetic else ""

    # 1. Congestion & Overall Status
    if any(k in q for k in ["congestion", "status", "condition", "flow", "situation"]):
        return (
            f"{prefix}🚦 **Current Junction Status: {overall_level}**\n\n"
            f"- Estimated Flow Rate: **{overall_flow:.1f} vehicles/minute**\n"
            f"- Active Vehicles in Frame: **{current_count}**\n"
            f"- Cumulative Unique Crossings: **{cumulative_count:,}**\n\n"
            f"The junction is operating under **{overall_level}** traffic conditions based on real-time flow rate thresholds."
        )

    # 2. Vehicle Counts (Current vs Cumulative)
    if any(k in q for k in ["how many", "count", "number of vehicles", "total", "unique"]):
        if "current" in q or "now" in q or "frame" in q or "visible" in q:
            return (
                f"{prefix}🚗 **Current In-Frame Vehicles**: **{current_count}** active vehicles.\n"
                f"- Cars: {cur_categories.get('cars', 0)}\n"
                f"- Trucks: {cur_categories.get('trucks', 0)}\n"
                f"- Buses: {cur_categories.get('buses', 0)}\n"
                f"- Two-Wheelers: {cur_categories.get('two_wheelers', 0)}"
            )
        else:
            return (
                f"{prefix}📊 **Traffic Count Summary**:\n\n"
                f"- **Currently Visible**: **{current_count}** vehicles in camera view.\n"
                f"- **Cumulative Unique**: **{cumulative_count:,}** distinct vehicles tracked throughout this session.\n\n"
                f"**Cumulative Breakdown by Category**:\n"
                f"• Cars: **{cars:,}**\n"
                f"• Two-Wheelers: **{bikes:,}**\n"
                f"• Trucks: **{trucks:,}**\n"
                f"• Buses: **{buses:,}**"
            )

    # 3. Category Breakdown / Heavy Vehicles
    if any(k in q for k in ["category", "categories", "truck", "bus", "heavy", "bike", "motorcycle", "car"]):
        return (
            f"{prefix}🚛 **Vehicle Classification Breakdown**:\n\n"
            f"- **Cars**: {cars:,} ({(cars/max(cumulative_count,1)*100):.1f}%)\n"
            f"- **Two-Wheelers / Motorcycles**: {bikes:,} ({(bikes/max(cumulative_count,1)*100):.1f}%)\n"
            f"- **Heavy Trucks**: {trucks:,} ({(trucks/max(cumulative_count,1)*100):.1f}%)\n"
            f"- **Buses**: {buses:,} ({(buses/max(cumulative_count,1)*100):.1f}%)\n\n"
            f"**Total Commercial/Heavy Vehicles**: **{heavy_total:,}** ({(heavy_total/max(cumulative_count,1)*100):.1f}% of total volume)."
        )

    # 4. Lane Breakdown
    if any(k in q for k in ["lane", "lanes", "corridor"]):
        lane_lines = []
        for l_name, l_data in lane_dynamics.items():
            clean_name = l_name.replace("_", " ").title()
            cnt = l_data.get("current_count", l_data.get("count", 0))
            lvl = l_data.get("congestion_level", "UNKNOWN")
            flow = l_data.get("flow_per_minute", 0.0)
            lane_lines.append(f"• **{clean_name}**: {cnt} vehicles | Flow: {flow:.1f} veh/min | Status: **{lvl}**")
        return (
            f"{prefix}🛣️ **Lane-Wise Traffic Occupancy**:\n\n"
            + "\n".join(lane_lines) +
            "\n\nEach lane's level is classified against single-lane saturation thresholds (Free &le; 10, Moderate &le; 20, Heavy > 20 veh/min)."
        )

    # 5. Prediction / Forecast / SARIMA
    if any(k in q for k in ["predict", "prediction", "forecast", "future", "sarima", "horizon", "10 min", "15 min"]):
        horizons = sarima_info.get("horizons", {})
        h5 = horizons.get("next_5_minutes", {})
        h10 = horizons.get("next_10_minutes", {})
        h15 = horizons.get("next_15_minutes", {})
        model_order = sarima_info.get("order", [1, 0, 1])

        return (
            f"{prefix}📈 **SARIMA Multi-Horizon Traffic Forecast** (Model: SARIMA{tuple(model_order)}):\n\n"
            f"• **Next 5 Minutes**: **{h5.get('predicted_vehicle_flow', 'N/A')} veh/min** &rarr; Level: **{h5.get('predicted_level', 'UNKNOWN')}** "
            f"(95% CI: [{h5.get('confidence_interval_95',{}).get('lower','N/A')} - {h5.get('confidence_interval_95',{}).get('upper','N/A')}])\n"
            f"• **Next 10 Minutes**: **{h10.get('predicted_vehicle_flow', 'N/A')} veh/min** &rarr; Level: **{h10.get('predicted_level', 'UNKNOWN')}**\n"
            f"• **Next 15 Minutes**: **{h15.get('predicted_vehicle_flow', 'N/A')} veh/min** &rarr; Level: **{h15.get('predicted_level', 'UNKNOWN')}**\n\n"
            f"Forecast status: {sarima_info.get('status', 'ok')}. Traffic is expected to remain consistent over the next quarter-hour."
        )

    # General Fallback
    return (
        f"{prefix}🤖 **TrafficVision Operational Summary**:\n\n"
        f"• **Junction Status**: **{overall_level}** ({overall_flow:.1f} veh/min)\n"
        f"• **Active in Camera**: **{current_count}** vehicles\n"
        f"• **Cumulative Tracked**: **{cumulative_count:,}** unique vehicles\n"
        f"• **SARIMA 15-Min Forecast**: **{sarima_info.get('horizons',{}).get('next_15_minutes',{}).get('predicted_vehicle_flow', 'N/A')} veh/min**\n\n"
        f"You can ask me specific questions such as:\n"
        f"- *'How many heavy vehicles have been counted?'*\n"
        f"- *'What is the current lane congestion?'*\n"
        f"- *'What is the SARIMA forecast for the next 15 minutes?'*\n"
        f"- *'How many vehicles are currently visible in the frame?'*"
    )


def query_gemini_chatbot(
    api_key: str,
    user_query: str,
    context: Dict[str, Any],
    history: List[Dict[str, str]],
) -> Optional[str]:
    """Send conversational query to Gemini API with full dashboard context."""
    # Build compact system context
    prompt = (
        f"You are the TrafficVision AI Operations Assistant for a Smart City Traffic Management Center. "
        f"Answer the user's question accurately using ONLY this real-time telemetry:\n"
        f"- Current In-Frame Vehicles: {context.get('current_vehicles_count', 0)}\n"
        f"- Cumulative Unique Vehicles: {context.get('cumulative_unique_count', 0)}\n"
        f"- Overall Junction Status: {context.get('overall_congestion_level', 'UNKNOWN')} ({context.get('overall_flow_per_min', 0):.1f} veh/min)\n"
        f"- Cumulative Vehicle Categories: {context.get('cumulative_categories', {})}\n"
        f"- Current Visible Categories: {context.get('current_categories', {})}\n"
        f"- Lane Dynamics: {context.get('lane_dynamics', {})}\n"
        f"- SARIMA Forecasting Horizons: {context.get('sarima_info', {}).get('horizons', {})}\n"
        f"- Data Mode: {'SYNTHETIC DEMO' if context.get('is_synthetic') else 'REAL VIDEO OBSERVATION'}\n\n"
        f"Rules: Be professional, concise (2-4 sentences or clean bullet points), direct, and courteous. "
        f"Distinguish between real observations and synthetic demo data if applicable. Never invent numbers."
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"

    # Format previous turns for conversational continuity
    contents = []
    # Add context as first system instruction
    contents.append({"role": "user", "parts": [{"text": f"System Context:\n{prompt}"}]})
    contents.append({"role": "model", "parts": [{"text": "Understood. I am ready to assist with real-time TrafficVision operational telemetry."}]})

    # Add last 3 user/assistant turns
    for msg in history[-4:]:
        role = "user" if msg["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})

    # Add current message
    contents.append({"role": "user", "parts": [{"text": user_query}]})

    payload = {
        "contents": contents,
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 300},
    }

    try:
        response = requests.post(url, json=payload, timeout=7.0)
        if response.status_code == 200:
            result = response.json()
            candidates = result.get("candidates", [])
            if candidates:
                text = candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                return text.strip()
    except Exception as exc:
        print(f"[Chatbot] Gemini API query failed: {exc}")

    return None


def render_chatbot_interface(context: Dict[str, Any]):
    """Render the professional conversational chat interface with history and prompt chips."""
    st.markdown(
        f"""
        <div style="background-color: {THEME['card_bg']}; padding: 18px 24px; border-radius: 12px;
                    border: 1px solid {THEME['card_border']}; margin-top: 15px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h3 style="color: {THEME['text_main']}; margin: 0; font-size: 18px; font-weight: 700;">
                        💬 TrafficVision AI Conversational Assistant
                    </h3>
                    <p style="color: {THEME['text_muted']}; margin: 4px 0 0 0; font-size: 13px;">
                        Interactive natural-language queries on vehicle counts, lane congestion, categories & SARIMA forecasting
                    </p>
                </div>
                <div>
                    <span style="font-size: 11px; background: #0E2A3A; color: {THEME['accent_cyan']}; border: 1px solid #0891B2;
                                 padding: 4px 10px; border-radius: 12px; font-weight: 600;">
                        Gemini AI / Fallback
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    # Initialize chat history in session state
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": "Hello! I am your **TrafficVision AI Assistant**. How can I help you analyze the traffic flow, vehicle counts, or SARIMA predictions today?",
            }
        ]

    # Quick prompt suggestion chips
    st.markdown("<div style='font-size: 12px; color: #94A3B8; margin-bottom: 8px;'>💡 Suggested Inquiries:</div>", unsafe_allow_html=True)
    c_p1, c_p2, c_p3, c_p4 = st.columns(4)
    suggested_clicked = None

    with c_p1:
        if st.button("🚦 What is junction status?", key="chip_1", use_container_width=True):
            suggested_clicked = "What is the overall junction congestion status and flow rate?"
    with c_p2:
        if st.button("🚗 Current vs Total counts?", key="chip_2", use_container_width=True):
            suggested_clicked = "What are the current in-frame vehicle counts versus cumulative unique counts?"
    with c_p3:
        if st.button("🛣️ Lane congestion breakdown?", key="chip_3", use_container_width=True):
            suggested_clicked = "Which lanes are most congested right now?"
    with c_p4:
        if st.button("📈 15-min SARIMA forecast?", key="chip_4", use_container_width=True):
            suggested_clicked = "What is the 15-minute SARIMA traffic prediction?"

    # Chat Display Container
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_messages:
            if msg["role"] == "user":
                st.markdown(
                    f"""
                    <div style="display: flex; justify-content: flex-end; margin-bottom: 12px;">
                        <div style="background-color: #1E3A8A; color: #FFFFFF; padding: 12px 18px; border-radius: 16px 16px 4px 16px;
                                    max-width: 75%; font-size: 14px; box-shadow: 0 2px 6px rgba(0,0,0,0.2);">
                            {msg['content']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div style="display: flex; justify-content: flex-start; margin-bottom: 14px;">
                        <div style="background-color: #151F32; color: #F8FAFC; padding: 14px 20px; border-radius: 16px 16px 16px 4px;
                                    max-width: 80%; font-size: 14px; border: 1px solid #22314E; line-height: 1.5; box-shadow: 0 2px 6px rgba(0,0,0,0.2);">
                            <div style="font-weight: 700; color: {THEME['accent_cyan']}; font-size: 12px; margin-bottom: 6px; text-transform: uppercase;">
                                🚦 TrafficVision AI
                            </div>
                            {msg['content']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Chat Input and Clear action
    col_input, col_clear = st.columns([5, 1])

    with col_input:
        user_input = st.chat_input("Ask TrafficVision AI about current vehicles, lanes, or predictions...")

    with col_clear:
        if st.button("🗑️ Clear", key="clear_chat_btn", use_container_width=True, help="Reset conversation history"):
            st.session_state.chat_messages = [
                {
                    "role": "assistant",
                    "content": "Conversation history cleared. How can I help you?",
                }
            ]
            st.rerun()

    # Handle Input submission (from chat_input or suggested chip)
    active_prompt = user_input or suggested_clicked

    if active_prompt:
        # Append User Message
        st.session_state.chat_messages.append({"role": "user", "content": active_prompt})

        # Generate Response
        with st.spinner("Analyzing traffic data and generating operational response..."):
            ai_response = None
            if api_key:
                ai_response = query_gemini_chatbot(
                    api_key=api_key,
                    user_query=active_prompt,
                    context=context,
                    history=st.session_state.chat_messages[:-1],
                )

            # If Gemini not available or API key absent, use intelligent rule fallback
            if not ai_response:
                ai_response = generate_rule_based_chat_response(active_prompt, context)

            st.session_state.chat_messages.append({"role": "assistant", "content": ai_response})

        st.rerun()

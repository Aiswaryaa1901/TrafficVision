"""AI Traffic Advisory component using Gemini API with intelligent rule-based fallback."""

import os
import requests
import streamlit as st
from typing import Dict, Any, Optional

from dashboard.config import THEME, STATUS_COLORS


def generate_rule_based_advisory(
    overall_level: str,
    overall_flow: float,
    lane_dynamics: Dict[str, Dict[str, Any]],
    horizons: Dict[str, Any],
) -> str:
    """Intelligent fallback advisory engine when Gemini API is unavailable or offline."""
    heavy_lanes = [
        name.replace("_", " ").title()
        for name, data in lane_dynamics.items()
        if data.get("congestion_level") == "HEAVY"
    ]
    moderate_lanes = [
        name.replace("_", " ").title()
        for name, data in lane_dynamics.items()
        if data.get("congestion_level") == "MODERATE"
    ]

    h10_level = horizons.get("next_10_minutes", {}).get("predicted_level", "UNKNOWN")
    h15_level = horizons.get("next_15_minutes", {}).get("predicted_level", "UNKNOWN")

    sentences = []

    # Current congestion insight
    if overall_level == "HEAVY":
        if heavy_lanes:
            sentences.append(
                f"Critical congestion detected: {', '.join(heavy_lanes)} {'is' if len(heavy_lanes)==1 else 'are'} "
                f"operating above threshold with an aggregate flow of {overall_flow:.1f} vehicles/min."
            )
        else:
            sentences.append(f"Aggregate junction flow ({overall_flow:.1f} veh/min) indicates HEAVY congestion.")
        sentences.append("Traffic operations personnel should verify corridor bottlenecks and review feeder lane signals.")
    elif overall_level == "MODERATE":
        sentences.append(
            f"Traffic flow is currently MODERATE ({overall_flow:.1f} veh/min). "
            f"{'Elevated volume noted on ' + ', '.join(moderate_lanes) + '.' if moderate_lanes else 'Corridors remain within sustainable bounds.'}"
        )
    else:
        sentences.append(
            f"Traffic flow is currently FREE and flowing smoothly at {overall_flow:.1f} vehicles/min. No bottlenecks observed."
        )

    # Predictive outlook insight
    if h10_level in ("HEAVY", "MODERATE") or h15_level in ("HEAVY", "MODERATE"):
        sentences.append(
            f"Predictive models indicate traffic will remain {h10_level or h15_level} over the next 10–15 minutes. "
            "Continuous automated monitoring is recommended."
        )
    elif h10_level == "FREE":
        sentences.append("Short-term forecasts indicate traffic pressure will stay low over the upcoming 15-minute horizon.")

    return " ".join(sentences)


def query_gemini_advisory(
    api_key: str,
    overall_level: str,
    overall_flow: float,
    lane_dynamics: Dict[str, Dict[str, Any]],
    horizons: Dict[str, Any],
) -> Optional[str]:
    """Call Google Gemini REST API directly using standard HTTP request."""
    # Compose compact structured prompt without video bytes or personal data
    lanes_summary = ", ".join(
        f"{name}: {data.get('count', 0)} veh, flow {data.get('flow_per_minute', 0):.1f}/min ({data.get('congestion_level', 'UNKNOWN')})"
        for name, data in lane_dynamics.items()
    )

    pred_summary = ", ".join(
        f"{k}: {v.get('predicted_vehicle_flow', 'N/A')} veh/min ({v.get('predicted_level', 'UNKNOWN')})"
        for k, v in horizons.items()
    )

    prompt = (
        f"You are TrafficVision AI, an intelligent smart-city traffic advisory assistant. "
        f"Analyze this telemetry and provide a concise, professional 2-3 sentence situational advisory for traffic managers:\n"
        f"- Overall Junction Status: {overall_level} ({overall_flow:.1f} veh/min)\n"
        f"- Lane-wise Breakdown: {lanes_summary}\n"
        f"- 5/10/15 min Forecast: {pred_summary}\n\n"
        f"Rules: Be professional, practical, and succinct. Do NOT claim automatic signal intervention. Only give advisory recommendations."
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 200},
    }

    try:
        response = requests.post(url, json=payload, timeout=6.0)
        if response.status_code == 200:
            result = response.json()
            candidates = result.get("candidates", [])
            if candidates:
                text = candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                return text.strip()
        else:
            print(f"[Dashboard Advisory] Gemini API HTTP {response.status_code}: {response.text[:100]}")
    except Exception as exc:
        print(f"[Dashboard Advisory] Gemini API request failed: {exc}")

    return None


def render_advisory_section(
    overall_level: str,
    overall_flow: float,
    lane_dynamics: Dict[str, Dict[str, Any]],
    horizons: Dict[str, Any],
):
    """Render the AI Advisory Panel with dynamic generate button and fallback status."""
    st.markdown(
        f"""
        <div style="background-color: {THEME['card_bg']}; padding: 18px 24px; border-radius: 12px;
                    border: 1px solid {THEME['card_border']}; margin-top: 15px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h3 style="color: {THEME['text_main']}; margin: 0; font-size: 18px; font-weight: 700;">
                        🤖 Smart Traffic Operations Advisory
                    </h3>
                    <p style="color: {THEME['text_muted']}; margin: 4px 0 0 0; font-size: 13px;">
                        Context-aware operational recommendations for traffic control officers
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    # Session State for advisory cache
    if "current_advisory" not in st.session_state:
        st.session_state.current_advisory = None
    if "advisory_engine" not in st.session_state:
        st.session_state.advisory_engine = "Rule-Based System"

    col_btn, col_key_info = st.columns([1, 2])
    with col_btn:
        generate_btn = st.button("✨ Refresh Advisory", use_container_width=True)

    with col_key_info:
        if api_key:
            st.caption(f"🔑 Gemini API Key configured via environment (`GEMINI_API_KEY`: `{api_key[:4]}...{api_key[-2:]}`)")
        else:
            st.caption("ℹ️ `GEMINI_API_KEY` not detected in environment. Running on built-in Rule-Based Intelligence engine.")

    # Generate or maintain advisory
    if generate_btn or st.session_state.current_advisory is None:
        ai_text = None
        if api_key:
            with st.spinner("Consulting Gemini AI Traffic Model..."):
                ai_text = query_gemini_advisory(
                    api_key, overall_level, overall_flow, lane_dynamics, horizons
                )
            if ai_text:
                st.session_state.current_advisory = ai_text
                st.session_state.advisory_engine = "Gemini 1.5 Flash AI"

        if not ai_text:
            st.session_state.current_advisory = generate_rule_based_advisory(
                overall_level, overall_flow, lane_dynamics, horizons
            )
            st.session_state.advisory_engine = "Rule-Based Intelligence (Deterministic Fallback)"

    # Render Advisory Card
    color = STATUS_COLORS.get(overall_level, THEME["color_unknown"])
    st.markdown(
        f"""
        <div style="background-color: #0E182B; border-radius: 12px; padding: 20px 24px;
                    border: 1px solid #1E2D4A; border-left: 6px solid {color}; position: relative;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                <span style="font-weight: 700; font-size: 14px; color: {THEME['accent_cyan']}; text-transform: uppercase;">
                    Operational Guidance
                </span>
                <span style="background: #18233A; color: {THEME['text_muted']}; border: 1px solid #283754;
                             padding: 2px 10px; border-radius: 12px; font-size: 11px; font-weight: 600;">
                    Engine: {st.session_state.advisory_engine}
                </span>
            </div>
            <p style="color: {THEME['text_main']}; font-size: 15px; line-height: 1.6; margin: 0; font-weight: 400;">
                {st.session_state.current_advisory}
            </p>
            <div style="margin-top: 14px; font-size: 12px; color: {THEME['text_muted']}; font-style: italic;">
                ⚠️ Disclaimer: Advisories provide decision-support information for human operators. The system does not directly actuate traffic signals or make autonomous enforcement decisions.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

"""Helper module to format and process traffic data for charts, metrics, and export."""

import pandas as pd
from typing import Any, Dict, List, Optional
from pathlib import Path

from dashboard.config import DASHBOARD_EXPORT_CSV, DASHBOARD_OUTPUT_DIR


def format_history_dataframe(history: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert traffic_report['history'] list into a structured pandas DataFrame."""
    if not history:
        return pd.DataFrame()

    records = []
    for item in history:
        flow = item.get("vehicle_flow") or {}
        congestion = item.get("congestion") or {}
        lanes = item.get("lanes") or {}

        row = {
            "minute_index": item.get("index", 0),
            "video_time": item.get("video_time", "00:00"),
            "total_flow": flow.get("total", 0),
            "flow_per_minute": item.get("flow_per_minute", 0.0),
            "congestion_level": congestion.get("level", "UNKNOWN"),
            "cars": flow.get("cars", 0),
            "buses": flow.get("buses", 0),
            "trucks": flow.get("trucks", 0),
            "two_wheelers": flow.get("two_wheelers", 0),
            "observed": item.get("observed", True),
            "complete": item.get("complete", True),
        }

        # Add lane-specific counts if present
        for lane_name, lane_info in lanes.items():
            l_flow = lane_info.get("vehicle_flow", {})
            row[f"{lane_name}_total"] = l_flow.get("total", 0)
            row[f"{lane_name}_level"] = lane_info.get("level", "UNKNOWN")

        records.append(row)

    df = pd.DataFrame(records)
    return df


def format_predictions_dataframe(report: Dict[str, Any]) -> pd.DataFrame:
    """Format prediction horizons into a structured table for Plotly visualization."""
    prediction = report.get("prediction", {})
    horizons = prediction.get("horizons", {})
    if not horizons:
        return pd.DataFrame()

    records = []
    for key, data in horizons.items():
        records.append({
            "horizon_key": key,
            "minutes_ahead": data.get("minutes", 0),
            "predicted_flow_per_min": data.get("predicted_vehicle_flow"),
            "predicted_total_in_window": data.get("predicted_vehicles_in_window"),
            "predicted_level": data.get("predicted_level", "UNKNOWN"),
        })

    df = pd.DataFrame(records)
    if not df.empty:
        df.sort_values(by="minutes_ahead", inplace=True)
    return df


def export_traffic_data_to_csv(report: Dict[str, Any], custom_path: Optional[Path] = None) -> Path:
    """Export the traffic history and predictions to a standalone CSV file in dashboard/outputs."""
    target_path = custom_path or DASHBOARD_EXPORT_CSV
    target_path.parent.mkdir(parents=True, exist_ok=True)

    df = format_history_dataframe(report.get("history", []))
    if df.empty:
        # Create minimal summary if history is empty
        latest = report.get("latest") or {}
        df = pd.DataFrame([{
            "report_status": report.get("status", "unknown"),
            "latest_level": latest.get("congestion", {}).get("level", "UNKNOWN"),
            "latest_flow": latest.get("flow_per_minute", 0),
        }])

    df.to_csv(target_path, index=False, encoding="utf-8")
    return target_path

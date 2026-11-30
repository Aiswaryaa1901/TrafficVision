"""Configuration and constants for the TrafficVision Dashboard."""

from pathlib import Path

# Paths
DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent

DEFAULT_VIDEO_PATH = PROJECT_ROOT / "sample_data" / "Traffic1.mp4"
DEFAULT_VEHICLE_COUNTS_PATH = PROJECT_ROOT / "vehicle_counting" / "vehicle_counts.json"
DEFAULT_VEHICLE_COUNTS_META_PATH = PROJECT_ROOT / "vehicle_counting" / "vehicle_counts_meta.json"
DEFAULT_TRAFFIC_REPORT_PATH = PROJECT_ROOT / "congestion_prediction" / "traffic_report.json"
HISTORICAL_SARIMA_REPORT_PATH = PROJECT_ROOT / "congestion_prediction" / "outputs" / "historical_sarima_report.json"
YOLO_MODEL_PATH = PROJECT_ROOT / "vehicle_detection" / "models" / "yolo11n.pt"

# Dashboard Outputs (separate from core project files to prevent overwriting)
DASHBOARD_OUTPUT_DIR = DASHBOARD_DIR / "outputs"
DASHBOARD_EXPORT_CSV = DASHBOARD_OUTPUT_DIR / "traffic_summary_export.csv"

# Theme & Colors (Professional Dark Navy & Charcoal with Cyan Accents)
THEME = {
    "bg_dark": "#0B1120",        # Deep Navy / Charcoal
    "card_bg": "#151F32",        # Elevated Card Surface
    "card_border": "#22314E",    # Subtle border
    "text_main": "#F8FAFC",      # Bright text
    "text_muted": "#94A3B8",     # Muted text
    "accent_cyan": "#06B6D4",    # Cyan accent
    "accent_blue": "#3B82F6",    # Blue accent
    # Status colors
    "color_free": "#10B981",     # Emerald Green
    "color_moderate": "#F59E0B", # Amber / Yellow
    "color_heavy": "#EF4444",    # Crimson Red
    "color_unknown": "#64748B",  # Slate
}

STATUS_COLORS = {
    "FREE": THEME["color_free"],
    "MODERATE": THEME["color_moderate"],
    "HEAVY": THEME["color_heavy"],
    "UNKNOWN": THEME["color_unknown"],
}

# Vehicle Category Colors for consistency in charts
CATEGORY_COLORS = {
    "cars": "#38BDF8",           # Light blue
    "buses": "#F59E0B",          # Amber
    "trucks": "#EC4899",         # Pink
    "two_wheelers": "#10B981",   # Green
}

# Directional & Lane definitions
DIRECTION_LABELS = {
    "towards_camera": "Towards Camera (Inbound)",
    "away_from_camera": "Away From Camera (Outbound)",
}

LANE_DISPLAY_NAMES = {
    "lane_1": "Lane 1 (Left)",
    "lane_2": "Lane 2 (Center-Left)",
    "lane_3": "Lane 3 (Center-Right)",
    "lane_4": "Lane 4 (Right)",
    "towards_camera": "Towards Camera",
    "away_from_camera": "Away From Camera",
}

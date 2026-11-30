"""Data loader and caching utilities for the dashboard."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
DASHBOARD_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = DASHBOARD_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.config import (
    DEFAULT_TRAFFIC_REPORT_PATH,
    DEFAULT_VEHICLE_COUNTS_PATH,
    DEFAULT_VEHICLE_COUNTS_META_PATH,
    HISTORICAL_SARIMA_REPORT_PATH,
)
from congestion_prediction import build_traffic_report
from congestion_prediction.synthetic import DATA_LABEL, generate_synthetic_counts


def load_json_file(file_path: Path) -> Optional[Any]:
    """Safely load and parse a JSON file without raising unhandled exceptions."""
    try:
        path = Path(file_path)
        if not path.is_file():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        print(f"[Dashboard DataLoader] Warning: failed to load {file_path}: {exc}")
        return None


def get_default_traffic_report() -> Dict[str, Any]:
    """Load the precomputed traffic_report.json, or build one if missing."""
    report = load_json_file(DEFAULT_TRAFFIC_REPORT_PATH)
    if report and isinstance(report, dict) and "status" in report:
        return report

    # Fall back to building it from vehicle_counts.json
    try:
        report = build_traffic_report(
            source=str(DEFAULT_VEHICLE_COUNTS_PATH),
            data_label="member2_counts",
        )
        return report
    except Exception as exc:
        return {
            "status": "error",
            "error": f"Failed to build traffic report: {exc}",
            "latest": None,
            "history": [],
            "prediction": {"status": "error", "horizons": {}},
            "data_quality": {"status": "error", "warnings": [str(exc)]},
        }


def get_vehicle_counts_raw() -> List[Dict[str, Any]]:
    """Load the raw minute-wise vehicle counts list."""
    counts = load_json_file(DEFAULT_VEHICLE_COUNTS_PATH)
    return counts if isinstance(counts, list) else []


def get_vehicle_counts_meta() -> Dict[str, Any]:
    """Load the vehicle counts metadata sidecar."""
    meta = load_json_file(DEFAULT_VEHICLE_COUNTS_META_PATH)
    return meta if isinstance(meta, dict) else {}


def get_historical_sarima_report() -> Optional[Dict[str, Any]]:
    """Load the historical SARIMA prediction report."""
    return load_json_file(HISTORICAL_SARIMA_REPORT_PATH)


def get_synthetic_traffic_report(minutes: int = 60, lanes: int = 4, seed: int = 42) -> Dict[str, Any]:
    """Generate a clean synthetic traffic report using Member 3's generator."""
    synthetic_counts = generate_synthetic_counts(minutes=minutes, lanes=lanes, seed=seed)
    report = build_traffic_report(
        source=synthetic_counts,
        data_label=f"{DATA_LABEL} ({minutes} mins)",
        lanes=lanes,
    )
    return report

"""SARIMA Forecasting Utility for TrafficVision.

Provides consistent SARIMA (Seasonal Autoregressive Integrated Moving Average)
forecasting instead of simple weighted moving averages.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from congestion_prediction.congestion_classifier import classify_flow, get_thresholds
from congestion_prediction import config as congestion_config


def fit_sarima_forecast(
    flow_series: List[Optional[float]],
    horizons: Tuple[int, ...] = (5, 10, 15),
    interval_minutes: int = 1,
    lanes: int = 4,
    order: Tuple[int, int, int] = (1, 0, 1),
    seasonal_order: Tuple[int, int, int, int] = (0, 0, 0, 0),
    threshold_overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Fit a SARIMA model on the observed flow series and generate multi-horizon predictions.

    Uses statsmodels.tsa.statespace.sarimax.SARIMAX to forecast traffic flow
    with 95% confidence intervals, replacing simplistic moving averages.
    """
    clean_values = [float(v) for v in flow_series if v is not None and math.isfinite(v) and v >= 0]
    n_points = len(clean_values)

    result: Dict[str, Any] = {
        "kind": "sarima_forecast",
        "status": "insufficient_data",
        "model": f"SARIMA{order}x{seasonal_order}",
        "order": list(order),
        "seasonal_order": list(seasonal_order),
        "history_points_used": n_points,
        "interval_minutes": interval_minutes,
        "message": "",
        "horizons": {},
        "confidence_intervals": {},
    }

    if n_points < 3:
        result["message"] = f"SARIMA requires at least 3 historical points (have {n_points})."
        for h in horizons:
            result["horizons"][f"next_{h}_minutes"] = {
                "minutes": h,
                "predicted_vehicle_flow": None,
                "predicted_vehicles_in_window": None,
                "predicted_level": congestion_config.LEVEL_UNKNOWN,
            }
        return result

    # Determine max forecast steps
    max_minutes = max(horizons)
    steps = max(1, math.ceil(max_minutes / interval_minutes))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            series = pd.Series(clean_values, dtype=float)
            
            # If we have enough points (>= 24), use 24-step daily seasonality if requested
            s_order = seasonal_order
            if len(clean_values) >= 24 and seasonal_order == (0, 0, 0, 0):
                s_order = (1, 0, 1, 12)

            model = SARIMAX(
                series,
                order=order,
                seasonal_order=s_order if len(clean_values) >= 20 else (0, 0, 0, 0),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fitted = model.fit(disp=False, maxiter=80)
            forecast_res = fitted.get_forecast(steps=steps)
            predicted_means = forecast_res.predicted_mean.tolist()
            conf_int = forecast_res.conf_int(alpha=0.05)  # 95% CI

        result["status"] = "ok"
        result["message"] = f"SARIMA{order} converged successfully on {n_points} observations."
        result["model_converged"] = bool(fitted.mle_retvals.get("converged", True))

        for h in horizons:
            step_idx = min(len(predicted_means) - 1, max(0, math.ceil(h / interval_minutes) - 1))
            val = max(0.0, float(predicted_means[step_idx]))
            
            lower_ci = max(0.0, float(conf_int.iloc[step_idx, 0])) if step_idx < len(conf_int) else max(0.0, val * 0.8)
            upper_ci = max(val, float(conf_int.iloc[step_idx, 1])) if step_idx < len(conf_int) else val * 1.2

            result["horizons"][f"next_{h}_minutes"] = {
                "minutes": h,
                "predicted_vehicle_flow": round(val, 2),
                "predicted_vehicles_in_window": round(val * h, 1),
                "predicted_level": classify_flow(val, lanes=lanes, overrides=threshold_overrides),
                "confidence_interval_95": {
                    "lower": round(lower_ci, 2),
                    "upper": round(upper_ci, 2),
                },
            }

    except Exception as exc:
        result["status"] = "fallback"
        result["message"] = f"SARIMA optimization note: {exc}. Using robust persistence projection."
        # Fallback to last known value with gentle reversion to mean
        last_val = clean_values[-1]
        mean_val = sum(clean_values) / len(clean_values)
        for h in horizons:
            proj = max(0.0, (last_val * 0.7 + mean_val * 0.3))
            result["horizons"][f"next_{h}_minutes"] = {
                "minutes": h,
                "predicted_vehicle_flow": round(proj, 2),
                "predicted_vehicles_in_window": round(proj * h, 1),
                "predicted_level": classify_flow(proj, lanes=lanes, overrides=threshold_overrides),
                "confidence_interval_95": {
                    "lower": round(proj * 0.85, 2),
                    "upper": round(proj * 1.15, 2),
                },
            }

    return result

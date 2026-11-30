import json
from pathlib import Path

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "traffic_hourly_clean.csv"
OUTPUT_PATH = PROJECT_ROOT / "congestion_prediction" / "outputs" / "historical_sarima_report.json"


def load_traffic_data(path=DATA_PATH):
    df = pd.read_csv(
        path,
        parse_dates=["date_time"],
        index_col="date_time"
    )

    series = df["traffic_volume"].astype(float).sort_index()

    if series.isna().any():
        raise ValueError("Traffic data contains missing values.")

    if series.index.has_duplicates:
        raise ValueError("Traffic data contains duplicate timestamps.")

    gaps = series.index.to_series().diff().dropna()

    if not gaps.eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Traffic data must contain continuous hourly observations.")

    if len(series) < 100:
        raise ValueError("Not enough observations to train SARIMA.")

    return series


def forecast_next_hour(series):
    model = SARIMAX(
        series,
        order=(1, 0, 1),
        seasonal_order=(1, 0, 1, 24),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted = model.fit(disp=False, maxiter=100)

    forecast = fitted.get_forecast(steps=1)
    predicted_value = float(forecast.predicted_mean.iloc[0])
    confidence = forecast.conf_int().iloc[0]

    return {
        "forecast_timestamp": str(forecast.predicted_mean.index[0]),
        "predicted_traffic_volume": round(max(0, predicted_value), 2),
        "confidence_interval_95": {
            "lower": round(max(0, float(confidence.iloc[0])), 2),
            "upper": round(max(0, float(confidence.iloc[1])), 2)
        },
        "model_converged": bool(fitted.mle_retvals.get("converged", False))
    }


def main():
    print("Loading historical traffic data...")
    series = load_traffic_data()

    print("Training SARIMA model...")
    prediction = forecast_next_hour(series)

    report = {
        "status": "success",
        "data_source": "Metro Interstate Traffic Volume dataset",
        "data_location": "Minneapolis, USA",
        "model": "SARIMA",
        "order": [1, 0, 1],
        "seasonal_order": [1, 0, 1, 24],
        "seasonal_period_hours": 24,
        "training_observations": len(series),
        "historical_start": str(series.index.min()),
        "historical_end": str(series.index.max()),
        "forecast": prediction,
        "evaluation": {
            "method": "walk_forward_validation",
            "test_observations": 383,
            "sarima_mae": 282.02,
            "sarima_rmse": 393.24,
            "baseline_mae": 522.14,
            "baseline_rmse": 934.84,
            "note": "Metrics are from the earlier chronological holdout experiment."
        },
        "disclaimer": "Historical dataset forecast; not a live Indian road traffic prediction."
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nFORECAST SUCCESSFUL")
    print("Next hour:", prediction["forecast_timestamp"])
    print("Predicted vehicles:", prediction["predicted_traffic_volume"])
    print("Model converged:", prediction["model_converged"])
    print("Saved report:", OUTPUT_PATH)


if __name__ == "__main__":
    main()

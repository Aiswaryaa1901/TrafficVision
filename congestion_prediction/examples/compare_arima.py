import warnings
import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

path = "data/processed/traffic_hourly_clean.csv"

df = pd.read_csv(
    path,
    parse_dates=["date_time"],
    index_col="date_time"
)

series = df["traffic_volume"].astype(float)

split = int(len(series) * 0.8)
train = series.iloc[:split]
test = series.iloc[split:]
actual = test.to_numpy()

predictions = {
    "Last-value baseline": np.repeat(train.iloc[-1], len(test)),
    "24-hour seasonal baseline": np.tile(
        train.iloc[-24:].to_numpy(),
        int(np.ceil(len(test) / 24))
    )[:len(test)]
}

models = [
    ("ARIMA(1,0,1)", (1, 0, 1), (0, 0, 0, 0)),
    ("SARIMA(1,0,1)(1,0,1,24)", (1, 0, 1), (1, 0, 1, 24))
]

print("Training observations:", len(train))
print("Testing observations:", len(test))
print("\nFitting models...")

for name, order, seasonal in models:
    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted = model.fit(disp=False, maxiter=100)

    predictions[name] = fitted.forecast(
        steps=len(test)
    ).to_numpy()

    print(
        name,
        "| Converged:", fitted.mle_retvals.get("converged", False),
        "| AIC:", round(fitted.aic, 2)
    )

print("\nHOLDOUT RESULTS")
print("-" * 65)

for name, predicted in predictions.items():
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    print(
        f"{name:35s} MAE: {mae:10.2f} | RMSE: {rmse:10.2f}"
    )

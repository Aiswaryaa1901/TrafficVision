import warnings
import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

df = pd.read_csv(
    "data/processed/traffic_hourly_clean.csv",
    parse_dates=["date_time"],
    index_col="date_time"
)

series = df["traffic_volume"].astype(float)

split = int(len(series) * 0.8)
train = series.iloc[:split]
test = series.iloc[split:]

print("Training:", len(train))
print("Testing:", len(test))
print("Starting walk-forward validation...")

model = SARIMAX(
    train,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 24),
    enforce_stationarity=False,
    enforce_invertibility=False
)

fitted = model.fit(disp=False, maxiter=100)

predictions = []

for i in range(len(test)):
    forecast = fitted.forecast(steps=1)
    predictions.append(float(forecast.iloc[0]))

    fitted = fitted.append(
        test.iloc[[i]],
        refit=False
    )

    if (i + 1) % 50 == 0:
        print("Processed:", i + 1, "of", len(test))

actual = test.to_numpy()
predicted = np.array(predictions)

mae = np.mean(np.abs(actual - predicted))
rmse = np.sqrt(np.mean((actual - predicted) ** 2))

seasonal = series.shift(24).loc[test.index].to_numpy()
seasonal_mae = np.mean(np.abs(actual - seasonal))
seasonal_rmse = np.sqrt(np.mean((actual - seasonal) ** 2))

print("\nWALK-FORWARD RESULTS")
print("SARIMA MAE:", round(mae, 2))
print("SARIMA RMSE:", round(rmse, 2))
print("24-hour baseline MAE:", round(seasonal_mae, 2))
print("24-hour baseline RMSE:", round(seasonal_rmse, 2))

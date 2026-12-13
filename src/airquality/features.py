import pandas as pd

from airquality.config import FORECAST_HOURS

LAGS = [1, 3, 6, 12, 24]
WEATHER_COLUMNS = ["temperature", "humidity", "wind_speed", "precipitation"]
FEATURES = [
    "city",
    "horizon",
    "pm2_5",
    *[f"pm2_5_lag{lag}" for lag in LAGS],
    "pm2_5_mean24",
    "pm10",
    "no2",
    "o3",
    "hour",
    "weekday",
    "month",
    *WEATHER_COLUMNS,
]


def lookup(series, city, ts):
    return series.reindex(pd.MultiIndex.from_arrays([city, ts])).to_numpy()


def history_features(air):
    air = air.sort_values(["city", "ts"]).reset_index(drop=True)
    pm25 = air.set_index(["city", "ts"])["pm2_5"]
    base = air[["city", "ts", "pm2_5", "pm10", "no2", "o3"]].rename(columns={"ts": "made_at"})
    for lag in LAGS:
        base[f"pm2_5_lag{lag}"] = lookup(pm25, base["city"], base["made_at"] - pd.Timedelta(hours=lag))
    # time-based window, so the mean covers (made_at - 24h, made_at] even with gaps
    mean24 = air.set_index("ts").groupby("city")["pm2_5"].rolling("24h").mean()
    base["pm2_5_mean24"] = lookup(mean24, base["city"], base["made_at"])
    return base


def add_horizons(base, air, weather):
    rows = pd.concat(
        [
            base.assign(horizon=h, ts=base["made_at"] + pd.Timedelta(hours=h))
            for h in range(1, FORECAST_HOURS + 1)
        ],
        ignore_index=True,
    )
    rows["hour"] = rows["ts"].dt.hour
    rows["weekday"] = rows["ts"].dt.day_of_week
    rows["month"] = rows["ts"].dt.month
    rows = rows.merge(weather[["city", "ts", *WEATHER_COLUMNS]], on=["city", "ts"], how="left")

    pm25 = air.set_index(["city", "ts"])["pm2_5"]
    rows["target"] = lookup(pm25, rows["city"], rows["ts"])
    rows["yesterday"] = lookup(pm25, rows["city"], rows["ts"] - pd.Timedelta(hours=24))
    rows["city"] = rows["city"].astype("category")
    return rows


def build_features(air, weather):
    return add_horizons(history_features(air), air, weather)

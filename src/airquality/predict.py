from pathlib import Path

import joblib
import pandas as pd

from airquality import db
from airquality.config import MODELS_DIR
from airquality.features import add_horizons, history_features
from airquality.train import predict_pm25

RECENT_SQL = "SELECT * FROM {table} WHERE ts > (SELECT max(ts) FROM air_quality) - INTERVAL '{days} days'"


def read_recent(engine, table, days):
    df = db.read_sql(engine, RECENT_SQL.format(table=table, days=int(days)))
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def forecast(bundle, air, weather, since=None):
    base = history_features(air)
    if since is None:
        base = base[base["made_at"] == base.groupby("city")["made_at"].transform("max")]
    else:
        base = base[base["made_at"] > since]
    rows = add_horizons(base, air, weather)

    out = rows[["city", "made_at", "ts", "horizon"]].copy()
    out["city"] = out["city"].astype(str)
    out["pm2_5"] = predict_pm25(bundle["model"], rows[bundle["features"]])
    out["model_version"] = bundle["version"]
    return out.sort_values(["city", "made_at", "ts"]).reset_index(drop=True)


def run_prediction(engine, models_dir=MODELS_DIR, backfill_days=0):
    path = Path(models_dir) / "latest.joblib"
    if not path.exists():
        print(f"No model at {path}, run `airquality train` first")
        return pd.DataFrame()

    # 3 extra days of history cover the 24h lags and the rolling mean
    air = read_recent(engine, "air_quality", backfill_days + 3)
    if air.empty:
        print("No air quality data yet, run `airquality ingest` first")
        return pd.DataFrame()
    weather = read_recent(engine, "weather", backfill_days + 3)

    since = None
    if backfill_days:
        since = air["ts"].max() - pd.Timedelta(days=backfill_days)
    bundle = joblib.load(path)
    predictions = forecast(bundle, air, weather, since)
    db.upsert(engine, "predictions", predictions, ["city", "made_at", "ts"])

    print(f"Model {bundle['version']}: {len(predictions)} predictions")
    for city, group in predictions.groupby("city").tail(24).groupby("city"):
        print(
            f"  {city}: from {group['made_at'].iloc[0]:%Y-%m-%d %H:%M}, "
            f"next 24h PM2.5 {group['pm2_5'].min():.1f} to {group['pm2_5'].max():.1f}"
        )
    return predictions

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from airquality.features import FEATURES
from airquality.predict import forecast, run_prediction
from airquality.train import save_model, train_model

START = pd.Timestamp("2025-01-01", tz="UTC")
DAYS = 40


def make_data():
    rng = np.random.default_rng(0)
    air, weather = [], []
    for city, offset in [("A", 0), ("B", 10)]:
        ts = pd.date_range(START, periods=DAYS * 24, freq="h")
        daily = 8 * np.sin(2 * np.pi * ts.hour / 24)
        pm25 = 15 + offset + daily + rng.gamma(2, 2, len(ts))
        air.append(
            pd.DataFrame(
                {"city": city, "ts": ts, "pm2_5": pm25, "pm10": pm25 * 1.3, "no2": 20.0, "o3": 50 - daily}
            )
        )
        weather_ts = pd.date_range(START, periods=DAYS * 24 + 48, freq="h")
        weather.append(
            pd.DataFrame(
                {
                    "city": city,
                    "ts": weather_ts,
                    "temperature": 10 + 5 * np.sin(2 * np.pi * weather_ts.hour / 24),
                    "humidity": rng.uniform(40, 90, len(weather_ts)),
                    "wind_speed": rng.uniform(0, 20, len(weather_ts)),
                    "precipitation": 0.0,
                }
            )
        )
    return pd.concat(air, ignore_index=True), pd.concat(weather, ignore_index=True)


@pytest.fixture(scope="module")
def trained():
    air, weather = make_data()
    model, metrics = train_model(air, weather)
    return air, weather, model, metrics


def test_train_model_returns_metrics(trained):
    _, _, _, metrics = trained

    for key in ["train_rows", "test_rows", "mae", "rmse", "mae_persistence", "mae_yesterday"]:
        assert key in metrics
    assert metrics["train_rows"] > 0 and metrics["test_rows"] > 0
    assert np.isfinite(metrics["mae"])

    by_horizon = metrics["mae_by_horizon"]
    assert set(by_horizon) == {"model", "persistence", "yesterday"}
    assert all(len(values) == 24 for values in by_horizon.values())

    importance = metrics["importance"]
    assert set(importance) == set(FEATURES)
    assert list(importance.values()) == sorted(importance.values(), reverse=True)

    json.dumps(by_horizon)
    json.dumps(importance)


def test_forecast_returns_24_rows_per_city(trained):
    air, weather, model, _ = trained
    # city B is two hours behind, its forecast should start from its own latest hour
    air = air[~((air["city"] == "B") & (air["ts"] > air["ts"].max() - pd.Timedelta(hours=2)))]
    bundle = {"model": model, "version": "test", "features": FEATURES}

    out = forecast(bundle, air, weather)

    assert list(out.columns) == ["city", "made_at", "ts", "horizon", "pm2_5", "model_version"]
    assert out.groupby("city").size().to_dict() == {"A": 24, "B": 24}
    latest = air.groupby("city")["ts"].max()
    assert (out["made_at"] == out["city"].map(latest)).all()
    assert (out["ts"] == out["made_at"] + pd.to_timedelta(out["horizon"], unit="h")).all()
    assert out["pm2_5"].notna().all() and (out["pm2_5"] >= 0).all()
    assert (out["model_version"] == "test").all()


def test_forecast_backfill_covers_every_hour_since(trained):
    air, weather, model, _ = trained
    bundle = {"model": model, "version": "test", "features": FEATURES}
    since = air["ts"].max() - pd.Timedelta(hours=5)

    out = forecast(bundle, air, weather, since)

    assert out.groupby("city")["made_at"].nunique().to_dict() == {"A": 5, "B": 5}
    assert len(out) == 2 * 5 * 24
    assert (out["made_at"] > since).all()


def test_save_model_promotes_only_when_asked(trained, tmp_path):
    _, _, model, _ = trained

    save_model(model, "v1", tmp_path / "models", promote=False)
    assert (tmp_path / "models" / "model_v1.joblib").exists()
    assert not (tmp_path / "models" / "latest.joblib").exists()

    save_model(model, "v2", tmp_path / "models", promote=True)
    assert joblib.load(tmp_path / "models" / "latest.joblib")["version"] == "v2"


def test_run_prediction_without_model_returns_empty(tmp_path):
    assert run_prediction(engine=None, models_dir=tmp_path).empty

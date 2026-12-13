import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from airquality import db
from airquality.config import MODELS_DIR, TEST_DAYS
from airquality.features import FEATURES, add_horizons, history_features

# a random quarter of the made_at hours is enough and keeps training fast
TRAIN_FRACTION = 0.25
IMPORTANCE_ROWS = 3000


def read_table(engine, table):
    df = db.read_sql(engine, f"SELECT * FROM {table}")
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def split(air, weather):
    base = history_features(air)
    cutoff = base["made_at"].max() - pd.Timedelta(days=TEST_DAYS)
    train_base = base[base["made_at"] <= cutoff].sample(frac=TRAIN_FRACTION, random_state=0)
    train = add_horizons(train_base, air, weather)
    test = add_horizons(base[base["made_at"] > cutoff], air, weather)
    # training targets must not reach into the test period either
    train = train[(train["ts"] <= cutoff) & train["target"].notna()]
    test = test[test["target"].notna() & test["yesterday"].notna()]
    return train, test


def fit(train):
    # the target is the change of log1p(pm2_5) since made_at
    # 1/horizon weights keep the large long-horizon errors from drowning out the short ones
    change = np.log1p(train["target"]) - np.log1p(train["pm2_5"])
    model = HistGradientBoostingRegressor(max_iter=300, early_stopping=False, random_state=0)
    return model.fit(train[FEATURES], change, sample_weight=1 / train["horizon"])


def predict_pm25(model, X):
    change = model.predict(X)
    return np.maximum(np.expm1(np.log1p(X["pm2_5"].to_numpy()) + change), 0)


def mae(y, pred):
    return float(np.mean(np.abs(y - pred)))


def rmse(y, pred):
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def mae_by_horizon(test, pred):
    errors = (test["target"] - pred).abs()
    return errors.groupby(test["horizon"]).mean().round(3).tolist()


def importance(model, test):
    sample = test.sample(n=min(IMPORTANCE_ROWS, len(test)), random_state=0)
    result = permutation_importance(
        model,
        sample[FEATURES],
        sample["target"].to_numpy(),
        scoring=lambda fitted, X, y: -mae(y, predict_pm25(fitted, X)),
        n_repeats=3,
        random_state=0,
    )
    scores = {name: round(float(value), 4) for name, value in zip(FEATURES, result.importances_mean)}
    return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))


def train_model(air, weather):
    train, test = split(air, weather)
    model = fit(train)

    y = test["target"].to_numpy()
    pred = predict_pm25(model, test[FEATURES])
    persistence = test["pm2_5"].to_numpy()
    yesterday = test["yesterday"].to_numpy()
    metrics = {
        "train_rows": len(train),
        "test_rows": len(test),
        "mae": mae(y, pred),
        "rmse": rmse(y, pred),
        "mae_persistence": mae(y, persistence),
        "mae_yesterday": mae(y, yesterday),
        "mae_by_horizon": {
            "model": mae_by_horizon(test, pred),
            "persistence": mae_by_horizon(test, persistence),
            "yesterday": mae_by_horizon(test, yesterday),
        },
        "importance": importance(model, test),
    }
    return model, metrics


def save_model(model, version, models_dir, promote):
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"model_{version}.joblib"
    joblib.dump({"model": model, "version": version, "features": FEATURES}, path)
    if promote:
        # copy and rename, so a prediction running right now never reads a half-written file
        tmp = models_dir / "latest.joblib.tmp"
        shutil.copyfile(path, tmp)
        tmp.replace(models_dir / "latest.joblib")
    return path


def run_training(engine, models_dir=MODELS_DIR):
    air = read_table(engine, "air_quality")
    weather = read_table(engine, "weather")

    start = time.time()
    model, metrics = train_model(air, weather)
    seconds = time.time() - start

    trained_at = pd.Timestamp.now(tz="UTC")
    version = trained_at.strftime("%Y%m%d-%H%M%S")
    promoted = metrics["mae"] < metrics["mae_persistence"]
    path = save_model(model, version, models_dir, promoted)

    row = {
        "version": version,
        "trained_at": trained_at,
        "train_rows": metrics["train_rows"],
        "test_rows": metrics["test_rows"],
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "mae_persistence": metrics["mae_persistence"],
        "mae_yesterday": metrics["mae_yesterday"],
        "promoted": promoted,
        "mae_by_horizon": json.dumps(metrics["mae_by_horizon"]),
        "importance": json.dumps(metrics["importance"]),
    }
    db.upsert(engine, "model_runs", pd.DataFrame([row]), ["version"])

    print(f"Trained {path} in {seconds:.0f}s on {metrics['train_rows']} rows")
    print(
        f"Test MAE {metrics['mae']:.2f} (persistence {metrics['mae_persistence']:.2f}, "
        f"yesterday {metrics['mae_yesterday']:.2f}), RMSE {metrics['rmse']:.2f}"
    )
    print("Promoted to latest.joblib" if promoted else "Not promoted: no better than persistence")
    return row

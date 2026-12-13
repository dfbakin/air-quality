import argparse

import requests

from airquality import db
from airquality.config import MODELS_DIR
from airquality.ingest import ingest
from airquality.predict import run_prediction
from airquality.seed import load_seed, save_seed
from airquality.train import run_training

BACKFILL_DAYS = 7


def train_and_forecast(engine):
    if not (MODELS_DIR / "latest.joblib").exists():
        run_training(engine)
    # first run: also forecast the past week (out-of-sample) for the dashboard's accuracy chart
    backfill_days = BACKFILL_DAYS if db.count(engine, "predictions") == 0 else 0
    run_prediction(engine, backfill_days=backfill_days)


def bootstrap(engine):
    if db.count(engine, "air_quality") == 0:
        load_seed(engine)
    try:
        ingest(engine)
    except requests.RequestException as error:
        print(f"Could not download fresh data, going on with the data we have: {error}")
    train_and_forecast(engine)


def main(argv=None):
    commands = ["init-db", "ingest", "train", "predict", "bootstrap", "seed", "save-seed"]
    parser = argparse.ArgumentParser(prog="airquality", description="PM2.5 forecasting pipeline")
    parser.add_argument("command", choices=commands)
    command = parser.parse_args(argv).command

    engine = db.get_engine()
    db.init_db(engine)

    if command == "ingest":
        ingest(engine)
    elif command == "train":
        run_training(engine)
    elif command == "predict":
        run_prediction(engine)
    elif command == "bootstrap":
        bootstrap(engine)
    elif command == "seed":
        load_seed(engine)
        train_and_forecast(engine)
    elif command == "save-seed":
        save_seed(engine)


if __name__ == "__main__":
    main()

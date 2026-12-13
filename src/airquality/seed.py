import pandas as pd

from airquality import db
from airquality.config import CITIES, SEED_DIR

TABLES = ["air_quality", "weather"]


def read_seed(table, seed_dir=SEED_DIR):
    df = pd.read_csv(seed_dir / f"{table}.csv.gz")
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df[df["city"].isin(list(CITIES))]


def load_seed(engine, seed_dir=SEED_DIR):
    if not (seed_dir / "air_quality.csv.gz").exists():
        print(f"No seed snapshot in {seed_dir}, skipping")
        return
    for table in TABLES:
        n = db.upsert(engine, table, read_seed(table, seed_dir), ["city", "ts"])
        print(f"Loaded {n} {table} rows from {seed_dir}")


def save_seed(engine, seed_dir=SEED_DIR):
    seed_dir.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        df = db.read_sql(engine, f"SELECT * FROM {table} ORDER BY city, ts")
        df.round(2).to_csv(seed_dir / f"{table}.csv.gz", index=False)
        print(f"Saved {len(df)} {table} rows to {seed_dir}")

import pandas as pd
from sqlalchemy import create_engine, text

from airquality.config import DATABASE_URL

SCHEMA = """
CREATE TABLE IF NOT EXISTS air_quality (
    city TEXT NOT NULL,
    ts TIMESTAMPTZ NOT NULL,
    pm2_5 REAL,
    pm10 REAL,
    no2 REAL,
    o3 REAL,
    PRIMARY KEY (city, ts)
);

CREATE TABLE IF NOT EXISTS weather (
    city TEXT NOT NULL,
    ts TIMESTAMPTZ NOT NULL,
    temperature REAL,
    humidity REAL,
    wind_speed REAL,
    precipitation REAL,
    PRIMARY KEY (city, ts)
);

CREATE TABLE IF NOT EXISTS predictions (
    city TEXT NOT NULL,
    made_at TIMESTAMPTZ NOT NULL,
    ts TIMESTAMPTZ NOT NULL,
    horizon INTEGER NOT NULL,
    pm2_5 REAL,
    model_version TEXT,
    PRIMARY KEY (city, made_at, ts)
);

CREATE TABLE IF NOT EXISTS model_runs (
    version TEXT PRIMARY KEY,
    trained_at TIMESTAMPTZ NOT NULL,
    train_rows INTEGER,
    test_rows INTEGER,
    mae REAL,
    rmse REAL,
    mae_persistence REAL,
    mae_yesterday REAL,
    promoted BOOLEAN,
    mae_by_horizon TEXT,
    importance TEXT
)
"""


def get_engine(url=DATABASE_URL):
    return create_engine(url)


def init_db(engine):
    with engine.begin() as conn:
        for statement in SCHEMA.split(";"):
            if statement.strip():
                conn.execute(text(statement))


def upsert(engine, table, df, keys):
    if df.empty:
        return 0
    columns = list(df.columns)
    updates = [c for c in columns if c not in keys]
    sql = (
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"VALUES ({', '.join(':' + c for c in columns)}) "
        f"ON CONFLICT ({', '.join(keys)}) DO "
    )
    if updates:
        sql += "UPDATE SET " + ", ".join(f"{c} = EXCLUDED.{c}" for c in updates)
    else:
        sql += "NOTHING"
    rows = df.astype(object).where(df.notna(), None).to_dict("records")
    with engine.begin() as conn:
        conn.execute(text(sql), rows)
    return len(rows)


def read_sql(engine, sql, **params):
    with engine.connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


def count(engine, table):
    with engine.connect() as conn:
        return conn.execute(text(f"SELECT count(*) FROM {table}")).scalar()


def last_ts(engine, table, city):
    with engine.connect() as conn:
        return conn.execute(
            text(f"SELECT max(ts) FROM {table} WHERE city = :city"), {"city": city}
        ).scalar()

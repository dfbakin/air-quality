from datetime import timedelta

import pandas as pd

from airquality import db, fetch
from airquality.config import CITIES, HISTORY_DAYS


def start_date(engine, table, city, today):
    last = db.last_ts(engine, table, city)
    if last is None:
        return today - timedelta(days=HISTORY_DAYS)
    return min(last.date(), today) - timedelta(days=2)


def ingest(engine):
    now = pd.Timestamp.now(tz="UTC").floor("h")
    today = now.date()
    for city, (lat, lon) in CITIES.items():
        air = fetch.fetch_air_quality(lat, lon, start_date(engine, "air_quality", city, today), today)
        air = air[air["ts"] <= now].dropna(subset=["pm2_5"])
        weather = fetch.fetch_weather(
            lat, lon, start_date(engine, "weather", city, today), today + timedelta(days=2)
        )
        n_air = db.upsert(engine, "air_quality", air.assign(city=city), ["city", "ts"])
        n_weather = db.upsert(engine, "weather", weather.assign(city=city), ["city", "ts"])
        print(f"{city}: {n_air} air quality rows, {n_weather} weather rows")

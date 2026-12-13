import time

import pandas as pd
import requests

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

AIR_VARS = {"pm2_5": "pm2_5", "pm10": "pm10", "nitrogen_dioxide": "no2", "ozone": "o3"}
WEATHER_VARS = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "wind_speed_10m": "wind_speed",
    "precipitation": "precipitation",
}


def parse_hourly(payload, variables):
    hourly = payload["hourly"]
    df = pd.DataFrame({"ts": pd.to_datetime(hourly["time"], utc=True)})
    for api_name, column in variables.items():
        df[column] = pd.to_numeric(pd.Series(hourly[api_name]), errors="coerce").astype(float)
    return df


def get_hourly(url, lat, lon, start, end, variables, retries=3):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(variables),
        "timezone": "UTC",
    }
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            return parse_hourly(response.json(), variables)
        except requests.RequestException as error:
            if attempt == retries:
                raise
            print(f"Request failed ({error}), retrying in {30 * attempt}s")
            time.sleep(30 * attempt)


def fetch_air_quality(lat, lon, start, end):
    return get_hourly(AIR_URL, lat, lon, start, end, AIR_VARS)


def fetch_weather(lat, lon, start, end):
    return get_hourly(WEATHER_URL, lat, lon, start, end, WEATHER_VARS)

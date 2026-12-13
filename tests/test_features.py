import numpy as np
import pandas as pd

from airquality.features import FEATURES, LAGS, build_features

START = pd.Timestamp("2025-01-01", tz="UTC")


def hour(n):
    return START + pd.Timedelta(hours=n)


def make_data(hours=60):
    # pm2_5 equals the hour number (city B is shifted by 1000), so every lag is easy to check
    ts = pd.date_range(START, periods=hours, freq="h")
    air = pd.concat(
        [
            pd.DataFrame({"city": "A", "ts": ts, "pm2_5": np.arange(hours, dtype=float)}),
            pd.DataFrame({"city": "B", "ts": ts, "pm2_5": 1000 + np.arange(hours, dtype=float)}),
        ],
        ignore_index=True,
    )
    air["pm10"] = air["pm2_5"] + 1
    air["no2"] = air["pm2_5"] + 2
    air["o3"] = air["pm2_5"] + 3

    # weather runs 48h past the last air hour, like the forecast rows in the table
    weather_ts = pd.date_range(START, periods=hours + 48, freq="h")
    weather = pd.concat(
        [
            pd.DataFrame(
                {
                    "city": city,
                    "ts": weather_ts,
                    "temperature": np.arange(hours + 48, dtype=float),
                    "humidity": 50.0,
                    "wind_speed": 3.0,
                    "precipitation": 0.0,
                }
            )
            for city in ["A", "B"]
        ],
        ignore_index=True,
    )
    return air, weather


def pick(rows, city, made_at, horizon):
    match = rows[(rows["city"] == city) & (rows["made_at"] == hour(made_at)) & (rows["horizon"] == horizon)]
    assert len(match) == 1
    return match.iloc[0]


def test_lags_target_and_weather_line_up():
    air, weather = make_data()
    rows = build_features(air, weather)

    row = pick(rows, "A", 30, 5)
    assert row["ts"] == hour(35)
    assert row["pm2_5"] == 30
    assert [row[f"pm2_5_lag{lag}"] for lag in LAGS] == [29, 27, 24, 18, 6]
    assert row["pm2_5_mean24"] == np.mean(np.arange(7, 31))
    assert (row["pm10"], row["no2"], row["o3"]) == (31, 32, 33)
    assert row["target"] == 35
    assert row["yesterday"] == 11
    assert row["temperature"] == 35
    # hour 35 is 2025-01-02 11:00, a Thursday
    assert (row["hour"], row["weekday"], row["month"]) == (11, 3, 1)

    other = pick(rows, "B", 30, 5)
    assert other["pm2_5"] == 1030
    assert other["pm2_5_lag24"] == 1006
    assert other["target"] == 1035


def test_one_row_per_city_made_at_and_horizon():
    air, weather = make_data()
    rows = build_features(air, weather)

    assert len(rows) == 2 * 60 * 24
    assert set(FEATURES) <= set(rows.columns)
    assert rows["horizon"].between(1, 24).all()
    assert pick(rows, "A", 50, 9)["target"] == 59
    assert np.isnan(pick(rows, "A", 50, 10)["target"])
    # the latest made_at still gets target-hour weather from the forecast rows
    assert pick(rows, "A", 59, 24)["temperature"] == 83


def test_features_do_not_use_the_future():
    air, weather = make_data()
    changed = air.copy()
    changed.loc[changed["ts"] > hour(30), ["pm2_5", "pm10", "no2", "o3"]] = -1.0

    before = build_features(air, weather)
    after = build_features(changed, weather)
    before = before[before["made_at"] == hour(30)].reset_index(drop=True)
    after = after[after["made_at"] == hour(30)].reset_index(drop=True)

    pd.testing.assert_frame_equal(before[FEATURES], after[FEATURES])
    assert (after["target"] == -1).all()


def test_missing_hour_gives_nan_lag_instead_of_shifting():
    air, weather = make_data()
    air = air[~((air["city"] == "A") & (air["ts"] == hour(29)))]
    rows = build_features(air, weather)

    row = pick(rows, "A", 30, 1)
    assert np.isnan(row["pm2_5_lag1"])
    assert row["pm2_5_lag3"] == 27

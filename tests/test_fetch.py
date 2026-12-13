from airquality.fetch import AIR_VARS, parse_hourly


def test_parse_hourly_renames_columns_and_uses_utc():
    payload = {
        "hourly": {
            "time": ["2025-01-01T00:00", "2025-01-01T01:00"],
            "pm2_5": [10.5, None],
            "pm10": [20.0, 21.0],
            "nitrogen_dioxide": [30.0, 31.0],
            "ozone": [40.0, 41.0],
        }
    }

    df = parse_hourly(payload, AIR_VARS)

    assert list(df.columns) == ["ts", "pm2_5", "pm10", "no2", "o3"]
    assert str(df["ts"].dt.tz) == "UTC"
    assert df["pm2_5"].iloc[0] == 10.5
    assert df["pm2_5"].isna().iloc[1]

import pandas as pd

from airquality.seed import read_seed


def test_read_seed_parses_utc_and_keeps_known_cities(tmp_path):
    pd.DataFrame(
        {
            "city": ["Berlin", "Atlantis"],
            "ts": ["2025-01-01 00:00:00+00:00", "2025-01-01 00:00:00+00:00"],
            "pm2_5": [10.5, 99.0],
        }
    ).to_csv(tmp_path / "air_quality.csv.gz", index=False)

    df = read_seed("air_quality", tmp_path)

    assert df["city"].tolist() == ["Berlin"]
    assert str(df["ts"].dt.tz) == "UTC"
    assert df["pm2_5"].iloc[0] == 10.5

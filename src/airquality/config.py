import os
from pathlib import Path

CITIES = {
    "Berlin": (52.52, 13.41),
    "Paris": (48.86, 2.35),
    "Madrid": (40.42, -3.70),
    "Warsaw": (52.23, 21.01),
    "Milan": (45.46, 9.19),
    "Krakow": (50.06, 19.94),
}

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg://airquality:airquality@localhost:5433/airquality"
)
MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
SEED_DIR = Path(os.getenv("SEED_DIR", "seed"))
HISTORY_DAYS = int(os.getenv("HISTORY_DAYS", "730"))
FORECAST_HOURS = 24
TEST_DAYS = 30

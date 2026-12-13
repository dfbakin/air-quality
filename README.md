# Air quality forecast

Hourly PM2.5 forecasts for the next 24 hours in Berlin, Paris, Madrid, Warsaw, Milan and Krakow. It's an end-to-end ML proof of concept on open data:

Open-Meteo → PostgreSQL → scikit-learn → Airflow → Streamlit, all in Docker.

![Dashboard](assets/overview.jpg)

## Run

You need Docker with Compose (`docker compose version`) and about 5 GB of disk space.

```bash
make up
```

The first start builds the images, which takes a few minutes. Then the bootstrap step:
1. loads the bundled 2-year snapshot from `seed/`
2. downloads the newer hours from Open-Meteo
3. trains the model and writes the forecasts

Without internet, it continues with the snapshot alone.

- Dashboard: http://localhost:8501
- Airflow: http://localhost:8080 (no login)
- Postgres: `localhost:5433`; user, password and database are all `airquality`

## Commands

| Command | What it does |
|---|---|
| `make up` | Build and start everything |
| `make down` | Stop, keep the data |
| `make clean` | Stop and delete the data and models |
| `make seed` | Load the bundled snapshot, train if there is no model yet, forecast. No internet needed |
| `make seed-snapshot` | Save the current database as the new snapshot in `seed/` |
| `make ingest` / `make train` / `make predict` | Run one pipeline step by hand |
| `make test` | Run the tests (no database or internet needed) |
| `make logs` / `make ps` | Show logs / service status |
| `make psql` | Open a SQL shell |

Airflow runs `airquality_hourly` (ingest → predict) every hour and `airquality_train` every day. To run one now, press ▶ next to it, then **Trigger**.

## How it works

- **Data:** hourly PM2.5, PM10, NO₂ and O₃, plus weather, including the 2-day weather forecast. Rows are upserted into Postgres.
- **Model:** one `HistGradientBoostingRegressor` for all cities and horizons from 1 to 24h. It trains in about 10 s. Features:
  - PM2.5 now, its lags and its 24h mean
  - the other pollutants
  - the city and calendar fields
  - the weather forecast for the target hour
- **Evaluation:** the last 30 days are held out. A new model is promoted only if it beats persistence ("PM2.5 stays as it is now"). Every run is logged in `model_runs`.
- **Forecasts:** every hour, 24 hours ahead for each city, written to `predictions`. The first run also backfills the past week, which the model never saw, so the dashboard can score forecasts right away.

| Test MAE, µg/m³ | All | 1h ahead | 24h ahead |
|---|---|---|---|
| Model | **6.5** | **2.1** | **7.5** |
| Persistence | 12.3 | 2.8 | 10.9 |
| Same hour yesterday | 10.8 | 10.9 | 10.9 |

![Model quality](assets/model.jpg)

## Configuration

- **Cities:** edit `CITIES` in `src/airquality/config.py`, then run `make up && make train`. New cities get `HISTORY_DAYS` of history (default 730, minimum 60; set it in `.env`, see `.env.example`), downloaded from the API.
- **Schedules:** `dags/airquality_hourly.py` and `dags/airquality_train.py`.

## Layout

```
src/airquality/   fetch, db, seed, ingest, features, train, predict, cli
dags/             Airflow DAGs; each task runs the `airquality` CLI
dashboard/        Streamlit app
seed/             bundled data snapshot
docker/           Dockerfiles and the Postgres init script
tests/            offline tests
```

## Local development

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/pytest -q
```

The CLI and the dashboard use the Docker Postgres on `localhost:5433`, and models go to `./models`:

```bash
export OMP_NUM_THREADS=4
.venv/bin/airquality train
.venv/bin/streamlit run dashboard/app.py
```

`OMP_NUM_THREADS=4` keeps training from slowing to a crawl on a busy machine.

## Notes

- Air-quality values are CAMS model output, not station measurements. The data source lives in `src/airquality/fetch.py`.
- The test MAE is slightly optimistic, because the past weather used for testing comes from short-range archived forecasts. The live scores on the dashboard are the honest number.
- This is a demo setup only: `airflow standalone`, no login, default passwords.
- Data: [Open-Meteo](https://open-meteo.com/en/license) (CC BY 4.0) and the Copernicus Atmosphere Monitoring Service.

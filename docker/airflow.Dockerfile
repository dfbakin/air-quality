FROM apache/airflow:slim-3.4.1-python3.12

# The slim image has no drivers for Airflow's own Postgres metadata DB.
RUN pip install --no-cache-dir "apache-airflow==3.4.1" psycopg2-binary==2.9.13 asyncpg==0.32.0

USER root
RUN mkdir -p /opt/models && chown 50000:0 /opt/models

# Our code lives in its own venv so its pins never clash with Airflow's.
COPY requirements.txt /opt/app/requirements.txt
RUN python -m venv /opt/app-venv \
    && /opt/app-venv/bin/pip install --no-cache-dir -r /opt/app/requirements.txt

COPY pyproject.toml /opt/app/pyproject.toml
COPY src /opt/app/src
RUN /opt/app-venv/bin/pip install --no-cache-dir --no-deps /opt/app

USER airflow
COPY dags /opt/airflow/dags

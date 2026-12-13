FROM python:3.12.16-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Same uid:gid as the Airflow image, so both can write the shared models volume.
RUN useradd --uid 50000 --gid 0 --create-home app \
    && mkdir -p /app /opt/models \
    && chown 50000:0 /app /opt/models

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml .
COPY src src
COPY dashboard dashboard
COPY seed seed
COPY tests tests
RUN pip install --no-deps .

USER 50000:0

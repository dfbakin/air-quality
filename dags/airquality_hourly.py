from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

with DAG(
    dag_id="airquality_hourly",
    schedule="@hourly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["airquality"],
):
    ingest = BashOperator(task_id="ingest", bash_command="/opt/app-venv/bin/airquality ingest")
    predict = BashOperator(task_id="predict", bash_command="/opt/app-venv/bin/airquality predict")

    ingest >> predict

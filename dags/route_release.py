"""Airflow управляет зависимостями. ML-окружение запускается отдельным процессом."""
import hashlib
import os
import subprocess
from pathlib import Path

import pendulum
from airflow import DAG
from airflow.operators.python import PythonOperator

ROOT = Path(__file__).resolve().parents[1]


def batch_id(run_id):
    return "af-" + hashlib.sha256(run_id.encode()).hexdigest()[:16]


def execute_step(step, dag_run, **context):
    target = (dag_run.conf or {}).get("target", "candidate")
    command = [str(ROOT / ".venv/bin/python"), "-m", "pipeline.run", step,
               "--target", target, "--batch", batch_id(dag_run.run_id)]
    env = dict(os.environ, ROUTE_DAG_RUN=dag_run.run_id)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


with DAG("route_release", start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
         schedule=None, catchup=False, max_active_runs=1,
         default_args={"retries": 0}, tags=["ml", "routing"]) as dag:
    prepare, evaluate, validate, publish = [
        PythonOperator(task_id=step, python_callable=execute_step,
                       op_kwargs={"step": step}, do_xcom_push=False)
        for step in ("prepare", "evaluate", "validate", "publish")
    ]
    prepare >> evaluate >> validate >> publish

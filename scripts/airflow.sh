#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export AIRFLOW_HOME="$PWD/.airflow" AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False AIRFLOW__CORE__EXECUTOR=SequentialExecutor
export AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=False
export MLFLOW_ENABLE_TELEMETRY=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv-airflow/bin/airflow db migrate
.venv-airflow/bin/python scripts/airflow_demo.py "$@"

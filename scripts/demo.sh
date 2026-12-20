#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MLFLOW_ENABLE_TELEMETRY=false
export PYTHONHASHSEED=0
export ROUTE_HOME="${ROUTE_HOME:-$PWD/work}"
.venv/bin/python -m pytest -q
.venv/bin/python -m pipeline.compare
.venv/bin/python -m pipeline.run all --target baseline
bash scripts/airflow.sh stable candidate fault candidate
.venv/bin/python -m scripts.rehearse

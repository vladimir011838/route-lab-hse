#!/usr/bin/env bash
# Локальная установка с разделением зависимостей Airflow и MLflow.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON_BIN:-python3.12}"
"$py" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Нужен Python 3.12"'
command -v git >/dev/null || { echo "Для работы проекта установите Git"; exit 1; }
install_environment() {
  local suffix="$1"
  local env=".venv$suffix"
  local req="requirements$suffix.txt"
  local pinned="locks/py312$suffix.txt"
  if [[ ! -x "$env/bin/python" ]]; then
    "$py" -m venv "$env"
  fi
  "$env/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12)'
  if command -v uv >/dev/null; then
    uv pip install --python "$env/bin/python" -r "$req" -c "$pinned"
  else
    "$env/bin/python" -m pip install -r "$req" -c "$pinned"
  fi
}
install_environment ""
if [[ "${1:-all}" != "quick" ]]; then
  install_environment "-airflow"
  install_environment "-dvc"
fi

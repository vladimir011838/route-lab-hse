"""Локальная проверка без записи в MLflow и без публикации."""
import argparse
import json
from pathlib import Path

from pipeline.core import TARGETS, compare

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=TARGETS, default="candidate")
    parser.add_argument("--out", type=Path, default=Path("work/check"))
    args = parser.parse_args()
    metrics = compare(args.out)
    print(json.dumps(metrics, indent=2))
    raise SystemExit(0 if metrics[args.target]["passed"] else 2)

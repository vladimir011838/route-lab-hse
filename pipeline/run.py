"""Четыре независимых шага. Состояние одного запуска находится в work/batches/<batch>."""
import argparse
import hashlib
import os
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np

from pipeline.core import (ROOT, INPUTS, TARGETS, digest, experiment, gate,
                           load_data, read, write)

HOME = Path(os.getenv("ROUTE_HOME", ROOT / "work")).resolve()
STEPS = ("prepare", "evaluate", "validate", "publish")


def code_hash():
    hasher = hashlib.sha256()
    files = [p for name in ("app", "pipeline", "dags") for p in (ROOT / name).glob("*.py")]
    for path in sorted(files + list(ROOT.glob("requirements*.txt"))):
        hasher.update(str(path.relative_to(ROOT)).encode())
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


def revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "archive-" + code_hash()[:12]


def prepare(folder, target):
    if (folder / "lineage.json").exists():
        check_inputs(folder, target)
        return
    folder.mkdir(parents=True, exist_ok=True)
    for name in INPUTS:
        (folder / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, folder / name)
    cfg, *_ = load_data(folder)
    libs = ["scikit-learn", "scipy", "joblib", "numpy", "mlflow", "pandas", "pydantic",
            "fastapi", "uvicorn", "PyYAML", "matplotlib", "pytest", "httpx", "threadpoolctl"]
    write(folder / "lineage.json", {
        "batch": folder.name, "target": target, "commit": revision(), "source_sha256": code_hash(),
        "dag_run_id": os.getenv("ROUTE_DAG_RUN", "cli"), "train_version": cfg["train_version"],
        "eval_version": cfg["eval_version"], "shift_version": "shift-v1",
        "sha256": {name: digest(folder / name) for name in INPUTS},
        "python": platform.python_version(), "versions": {p: version(p) for p in libs},
        "command": f"python -m pipeline.run all --target {target} --batch {folder.name}",
        "started_utc": datetime.now(timezone.utc).isoformat(),
    })


def check_inputs(folder, target):
    meta = read(folder / "lineage.json")
    if meta["target"] != target or meta["source_sha256"] != code_hash():
        raise ValueError("Конфигурация или код изменились. Нужен новый batch")
    for name, sha in meta["sha256"].items():
        if digest(folder / name) != sha or digest(ROOT / name) != sha:
            raise ValueError(f"Вход изменился: {name}")
    return meta


def plot_matrix(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(5.6, 4))
    ConfusionMatrixDisplay(np.array(result["matrix"]), display_labels=result["labels"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set(xlabel="Прогноз", ylabel="Верная очередь", title="Маршрутизация • eval-v1")
    fig.tight_layout()
    fig.savefig(path, dpi=145)
    plt.close(fig)


def evaluate(folder, target):
    from pipeline.tracking import record
    meta = check_inputs(folder, target)
    if (folder / "run.json").exists():
        return
    data = load_data(folder)
    model, report = experiment(target, data)
    write(folder / "report.json", report)
    plot_matrix(report["eval"], folder / "matrix.png")
    sample = np.array([r["text"] for r in data[1][:3]], dtype=str)
    record(HOME, folder, meta, model, report, sample)


def decision(folder, target):
    check_inputs(folder, target)
    report = read(folder / "report.json")
    run = read(folder / "run.json")
    cfg = load_data(folder)[0]
    metrics = report["eval"]["metrics"]
    if (report["target"] != target or run["params"]["target"] != target or
            run["tags"]["batch"] != folder.name or run["status"] != "FINISHED" or
            any(run["metrics"][k] != v for k, v in metrics.items())):
        raise ValueError("Расхождение отчёта и записи эксперимента")
    return {**gate(metrics, cfg["gate"]), "run_id": run["run_id"],
            "report_sha256": digest(folder / "report.json"), "run_sha256": digest(folder / "run.json")}


def validate(folder, target):
    verdict = decision(folder, target)
    write(folder / "gate.json", verdict)
    if not verdict["passed"]:
        raise SystemExit("BLOCKED: " + str(verdict["checks"]))


def publish(folder, target):
    verdict = read(folder / "gate.json")
    if not verdict["passed"] or verdict != decision(folder, target):
        raise SystemExit("Выпуск запрещён. Проверьте gate и контрольные суммы")
    if (folder / "published.json").exists():
        return
    from pipeline.tracking import register
    run, meta = read(folder / "run.json"), read(folder / "lineage.json")
    path, registry = register(HOME, run)
    release_id = run["run_id"]
    manifest = {**registry, "version": f"{target}-r{registry['registry_version']}",
                "target": target, "feature_version": run["tags"]["feature_version"],
                "commit": meta["commit"], "model_sha256": run["model_sha256"],
                "train_version": meta["train_version"], "eval_version": meta["eval_version"],
                "batch": folder.name, "source_sha256": meta["source_sha256"]}
    base = HOME / "releases"
    release = base / release_id
    if not release.exists():
        tmp = base / (".tmp-" + uuid4().hex)
        tmp.mkdir(parents=True)
        shutil.copyfile(path, tmp / "model.pkl")
        write(tmp / "manifest.json", manifest)
        tmp.rename(release)
    if digest(release / "model.pkl") != manifest["model_sha256"]:
        raise ValueError("Контрольная сумма публикации не совпала")
    pointer = base / "index.json"
    index = read(pointer) if pointer.exists() else {}
    if "current" in index:
        last = read(base / index["current"] / "manifest.json")
        if last["target"] != target or last["source_sha256"] != manifest["source_sha256"] or last["train_version"] != manifest["train_version"]:
            index["previous"] = index["current"]
    index.update(current=release_id)
    index[target] = release_id
    write(pointer, index)
    write(folder / "published.json", manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=(*STEPS, "all"))
    parser.add_argument("--target", choices=TARGETS, default="candidate")
    parser.add_argument("--batch")
    args = parser.parse_args()
    if args.step != "all" and not args.batch:
        parser.error("Для отдельного шага укажите --batch")
    batch = args.batch or args.target + "-" + uuid4().hex[:12]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", batch):
        parser.error("Недопустимый идентификатор")
    folder = HOME / "batches" / batch
    for func in (prepare, evaluate, validate, publish):
        if args.step in ("all", func.__name__):
            print(batch, func.__name__, flush=True)
            func(folder, args.target)


if __name__ == "__main__":
    main()

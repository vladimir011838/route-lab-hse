"""Реальные DagRun и TaskInstance в локальном режиме dag.test()."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from airflow import __version__
from airflow.models import DagBag
from airflow.utils import timezone

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.getenv("ROUTE_HOME", ROOT / "work")).resolve()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(targets):
    bag = DagBag(dag_folder=str(ROOT / "dags"), include_examples=False)
    if bag.import_errors:
        raise RuntimeError(bag.import_errors)
    dag = bag.dags["route_release"]
    graph = {t.task_id: sorted(t.downstream_task_ids) for t in dag.tasks}
    assert graph == {"prepare": ["evaluate"], "evaluate": ["validate"],
                     "validate": ["publish"], "publish": []}
    states = []
    for target in targets:
        pointer = HOME / "releases/index.json"
        before = read(pointer) if pointer.exists() else {}
        dr = dag.test(execution_date=timezone.utcnow(), run_conf={"target": target})
        batch = "af-" + hashlib.sha256(dr.run_id.encode()).hexdigest()[:16]
        folder = HOME / "batches" / batch
        tasks = {i.task_id: i.state for i in dr.get_task_instances()}
        after = read(pointer) if pointer.exists() else {}
        published = (folder / "published.json").exists()
        verdict = read(folder / "gate.json")
        entry = {"dag_run_id": dr.run_id, "batch": batch, "target": target, "state": dr.state,
                 "tasks": tasks, "gate": verdict["passed"], "mlflow_run": verdict["run_id"],
                 "published": published, "index_before": before, "index_after": after}
        if target == "fault":
            assert dr.state == "failed" and tasks["validate"] == "failed"
            assert tasks["publish"] == "upstream_failed" and not published
            assert not verdict["passed"] and before == after
        else:
            assert dr.state == "success" and set(tasks.values()) == {"success"}
            assert published and after["current"] == verdict["run_id"]
        states.append(entry)
    result = {"airflow": __version__, "dag": dag.dag_id, "dependencies": graph, "runs": states}
    out = HOME / "airflow_evidence.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("targets", nargs="*", default=["stable", "candidate", "fault", "candidate"])
    run(parser.parse_args().targets)

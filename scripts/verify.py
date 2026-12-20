"""Проверка ссылок между кодом, данными, MLflow, Airflow и логами поставки."""
import json

import mlflow
from mlflow.tracking import MlflowClient

from pipeline.core import ROOT, digest, read, load_data, experiment
from pipeline.run import code_hash
from scripts.restore import restore, DEST


def main():
    restore()
    mlflow.set_tracking_uri("sqlite:///" + str(DEST / "tracking.db"))
    client = MlflowClient()
    base = ROOT / "artifacts"
    data = load_data()
    index = read(base / "runs/index.json")
    assert len(index) == 5
    registered = set()
    for entry in index:
        folder = base / "runs" / entry["batch"]
        meta = read(folder / "lineage.json")
        assert meta["source_sha256"] == code_hash()
        assert all(digest(ROOT / name) == sha for name, sha in meta["sha256"].items())
        report = read(folder / "report.json")
        gate = read(folder / "gate.json")
        assert gate["report_sha256"] == digest(folder / "report.json")
        assert gate["run_sha256"] == digest(folder / "run.json")
        run = client.get_run(entry["run_id"])
        assert run.data.tags["batch"] == entry["batch"]
        assert run.data.metrics["macro_f1"] == entry["macro_f1"]
        assert run.data.tags["gate"] == entry["gate"]
        _, replay = experiment(entry["target"], data)
        for group in ("eval", "shift"):
            assert replay[group]["matrix"] == report[group]["matrix"]
            assert replay[group]["metrics"] == report[group]["metrics"]
            assert [r["predicted"] for r in replay[group]["cases"]] == [
                r["predicted"] for r in report[group]["cases"]]
        if entry["registry_version"]:
            reg = client.get_model_version("TicketRouter", entry["registry_version"])
            assert reg.run_id == entry["run_id"] and gate["passed"]
            assert digest(DEST / "releases" / reg.run_id / "model.pkl") == entry["model_sha256"]
            registered.add(reg.run_id)
        else:
            assert not gate["passed"] and not (folder / "published.json").exists()
    assert registered == {v.run_id for v in client.search_model_versions("name = 'TicketRouter'")}
    airflow = read(base / "airflow.json")["runs"]
    assert [r["state"] for r in airflow] == ["success", "success", "failed", "success"]
    assert airflow[2]["index_before"] == airflow[2]["index_after"]
    assert airflow[2]["tasks"]["publish"] == "upstream_failed"
    assert all(r["mlflow_run"] == read(base / "runs" / r["batch"] / "run.json")["run_id"] for r in airflow)
    events = [json.loads(s) for s in (base / "http/requests.jsonl").read_text().splitlines()]
    assert len({r["request_id"] for r in events}) == len(events) == 90
    assert all(r["run_id"] in registered and "text" not in r and r["status"] < 500 for r in events)
    for target in ("stable", "candidate"):
        smoke = read(base / "container" / (target + ".json"))
        assert smoke["manifest"]["target"] == target and smoke["manifest"]["run_id"] in registered
        assert [x["http"] for x in smoke["responses"]] == [200] * 4 + [422] * 3
    print("Сверены 5 запусков MLflow, 4 регистрации, 4 DagRun и 90 запросов. Прогнозы воспроизведены.")


if __name__ == "__main__":
    main()

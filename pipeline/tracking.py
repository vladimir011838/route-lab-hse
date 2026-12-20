"""Локальный Tracking и Registry. Служебные каталоги не попадают в Git."""
from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient

from pipeline.core import digest, write

EXPERIMENT = "bank-ticket-routing"
NAME = "TicketRouter"


def connect(home):
    mlflow.set_tracking_uri(f"sqlite:///{home / 'tracking.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(home / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return MlflowClient()


def record(home, folder, meta, model, report, sample):
    client = connect(home)
    tags = {k: str(meta[k]) for k in ("commit", "batch", "train_version", "eval_version",
                                       "dag_run_id", "source_sha256")}
    tags.update({k: v for k, v in meta["sha256"].items()})
    tags["feature_version"] = report["features"]["version"]
    tags["gate"] = "passed" if report["gate"]["passed"] else "blocked"
    with mlflow.start_run(run_name=meta["target"], tags=tags) as run:
        params = {**report["model"], **report["features"], "target": meta["target"],
                  "algorithm": "TF-IDF + LogisticRegression", "python": meta["python"],
                  "train_size": 80, "label_swap": meta["target"] == "fault"}
        mlflow.log_params(params)
        mlflow.log_metrics(report["eval"]["metrics"])
        mlflow.log_metrics({"shift_" + k: v for k, v in report["shift"]["metrics"].items()})
        mlflow.log_metric("n_features", report["n_features"])
        for name in ("lineage.json", "report.json", "matrix.png", "params.yaml"):
            mlflow.log_artifact(str(folder / name), artifact_path="evaluation")
        signature = mlflow.models.infer_signature(sample, model.predict(sample))
        deps = [f"{p}=={version(p)}" for p in ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl")]
        info = mlflow.sklearn.log_model(
            model, name="router", serialization_format="pickle",
            signature=signature, pip_requirements=deps)
        run_id = run.info.run_id
        uri = info.model_uri
    saved = client.get_run(run_id)
    path = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri)) / "model.pkl"
    evidence = {
        "experiment": EXPERIMENT, "experiment_id": saved.info.experiment_id,
        "run_id": run_id, "status": saved.info.status, "model_uri": uri,
        "model_sha256": digest(path), "params": saved.data.params, "metrics": saved.data.metrics,
        "tags": {k: saved.data.tags[k] for k in tags},
        "artifacts": [a.path for a in client.list_artifacts(run_id, "evaluation")],
    }
    write(folder / "run.json", evidence)


def register(home, run):
    client = connect(home)
    versions = client.search_model_versions(f"run_id = '{run['run_id']}'")
    prior = [v for v in versions if v.name == NAME]
    reg = prior[0] if prior else mlflow.register_model(run["model_uri"], NAME)
    reg = client.get_model_version(NAME, reg.version)
    if reg.run_id != run["run_id"] or reg.status != "READY":
        raise RuntimeError("Нарушена связь Registry и Tracking")
    uri = f"models:/{NAME}/{reg.version}"
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri)) / "model.pkl"
    if digest(local) != run["model_sha256"]:
        raise RuntimeError("Файл в Registry отличается от проверенного")
    return local, {"registry": NAME, "registry_version": str(reg.version),
                   "registry_uri": uri, "registry_status": reg.status, "run_id": reg.run_id}

"""Открывает сохранённый эксперимент в изолированном каталоге work/reference."""
import shutil
import sqlite3
import tempfile
import zipfile

from pipeline.core import ROOT, digest, read, write

ARCHIVE = ROOT / "artifacts/tracking.zip"
SHA = "c46f6df521a2f33377a1640d52caf36e1e262669006cb9a882e93e266e7e77f3"
DEST = ROOT / "work/reference"


def restore():
    if digest(ARCHIVE) != SHA:
        raise RuntimeError("Архив не совпадает с исходным снимком")
    if DEST.exists():
        print("Снимок уже распакован. Данные не перезаписаны.")
        return
    DEST.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST.parent) as tmp:
        from pathlib import Path
        folder = Path(tmp) / "reference"
        with zipfile.ZipFile(ARCHIVE) as archive:
            archive.extractall(folder)
        db = sqlite3.connect(folder / "tracking.db")
        for table, field in [("experiments", "artifact_location"), ("runs", "artifact_uri"),
                             ("logged_models", "artifact_location"), ("model_versions", "storage_location")]:
            db.execute(f"UPDATE {table} SET {field}=replace({field},?,?)",
                       ("file:///DEMO_ROOT", DEST.as_uri()))
        db.commit()
        db.close()
        for path in folder.glob("mlruns/models/*/artifacts/MLmodel"):
            text = path.read_text().replace("file:///DEMO_ROOT", DEST.as_uri())
            path.write_text(text)
        index = {}
        for item in read(ROOT / "artifacts/runs/index.json"):
            batch = ROOT / "artifacts/runs" / item["batch"]
            if not item["registry_version"]:
                continue
            meta = read(batch / "published.json")
            model_id = read(batch / "run.json")["model_uri"].split("/")[-1]
            model = folder / "mlruns/models" / model_id / "artifacts/model.pkl"
            if digest(model) != meta["model_sha256"]:
                raise RuntimeError("Изменился артефакт модели")
            release = folder / "releases" / item["run_id"]
            write(release / "manifest.json", meta)
            shutil.copyfile(model, release / "model.pkl")
            index[item["target"]] = item["run_id"]
        index.update(current=index["candidate"], previous=index["stable"])
        write(folder / "releases/index.json", index)
        folder.rename(DEST)
    print("Восстановлены пять запусков MLflow и четыре зарегистрированных выпуска в work/reference")


if __name__ == "__main__":
    restore()

import json
import pickle
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.main import create_app, load_release
from pipeline.core import digest, load_data, train_model, write


@pytest.fixture
def api(tmp_path):
    cfg, train, *_ = load_data()
    model, _ = train_model(cfg, train, "stable")
    model.predict_proba = Mock(wraps=model.predict_proba)
    log = tmp_path / "events.jsonl"
    meta = {"version": "test", "run_id": "unit"}
    with TestClient(create_app(model, meta, log)) as client:
        yield client, model, log


def test_health_and_version(api):
    client, model, _ = api
    assert client.get("/health").json() == {"status": "ok", "version": "test"}
    assert client.get("/version").json()["run_id"] == "unit"
    model.predict_proba.assert_not_called()


def test_prediction_and_safe_log(api):
    client, model, log = api
    text = "Хочу открыть вклад на год"
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "deposit" and 0 <= data["score"] <= 1
    event = json.loads(log.read_text())
    assert event["request_id"] == data["request_id"] == response.headers["X-Request-ID"]
    assert event["label"] == data["label"] and event["status"] == 200
    assert event["version"] == data["version"] and event["run_id"] == data["run_id"]
    assert text not in log.read_text()
    model.predict_proba.assert_called_once()


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "   "}, {"text": None},
    {"text": 12}, {"text": "12"}, {"text": "до\nподмена"}, {"text": "а" * 501},
    {"text": "тест", "лишнее": True}, {"text": "скрыто\x00секрет"}])
def test_bad_input_never_calls_model(api, payload):
    client, model, log = api
    res = client.post("/predict", json=payload)
    assert res.status_code == 422 and "request_id" in res.json()
    assert "секрет" not in log.read_text() + res.text
    assert json.loads(log.read_text())["status"] == 422
    model.predict_proba.assert_not_called()


def test_too_large(api):
    client, model, _ = api
    assert client.post("/predict", json={"text": "а" * 5000}).status_code == 413
    model.predict_proba.assert_not_called()


def test_model_exception_does_not_leak(api):
    client, model, log = api
    model.predict_proba.side_effect = ValueError("скрытые данные")
    res = client.post("/predict", json={"text": "открыть вклад"})
    assert res.status_code == 503
    assert "скрытые данные" not in res.text + log.read_text()
    assert json.loads(log.read_text())["error_type"] == "ValueError"


def test_release_hash(tmp_path):
    write(tmp_path / "index.json", {"current": "r"})
    folder = tmp_path / "r"
    folder.mkdir()
    path = folder / "model.pkl"
    path.write_bytes(pickle.dumps(42))
    write(folder / "manifest.json", {"run_id": "r", "model_sha256": digest(path)})
    assert load_release(tmp_path, "current")[0] == 42
    path.write_bytes(b"damaged")
    with pytest.raises(RuntimeError):
        load_release(tmp_path, "current")

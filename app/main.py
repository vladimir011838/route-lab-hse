"""API учебного маршрутизатора. Запуск через uvicorn app.main:create_app --factory."""
import hashlib
import json
import logging
import os
import pickle
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schema import Prediction, Ticket


def get_logger(destination):
    logger = logging.getLogger("routing." + uuid4().hex)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if destination == "-":
        handler = logging.StreamHandler(sys.stdout)
    else:
        Path(destination).parent.mkdir(exist_ok=True, parents=True)
        handler = RotatingFileHandler(destination, maxBytes=2_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def load_release(folder, alias):
    index = json.loads((folder / "index.json").read_text())
    path = folder / index[alias]
    meta = json.loads((path / "manifest.json").read_text())
    data = (path / "model.pkl").read_bytes()
    if meta["run_id"] != index[alias] or hashlib.sha256(data).hexdigest() != meta["model_sha256"]:
        raise RuntimeError("Нарушена целостность выпуска")
    # Только локальные артефакты доверенного pipeline, путь не задаётся HTTP-клиентом.
    return pickle.loads(data), meta


def create_app(model=None, manifest=None, log_path=None):
    home = Path(os.getenv("ROUTE_HOME", "work"))
    if model is None:
        model, manifest = load_release(home / "releases", os.getenv("ROUTE_RELEASE", "current"))
    log = get_logger(log_path or os.getenv("ROUTE_LOG", str(home / "requests.jsonl")))
    app = FastAPI(title="Маршрутизация обращений", version="1.0.0")

    def error(request, status, message):
        return JSONResponse(status_code=status, content={
            "detail": message, "request_id": request.state.rid, "version": manifest["version"]})

    @app.middleware("http")
    async def observe(request: Request, call_next):
        start = perf_counter()
        request.state.rid = uuid4().hex
        request.state.fields = {}
        try:
            size = request.headers.get("content-length", "0")
            if not size.isdecimal() or int(size) > 4096 or len(await request.body()) > 4096:
                response = error(request, 413, "Лимит тела запроса — 4096 байт")
            else:
                response = await call_next(request)
        except Exception as exc:
            request.state.fields["error_type"] = type(exc).__name__
            response = error(request, 500, "Ошибка обработки запроса")
        route = request.scope.get("route")
        row = dict(time_utc=datetime.now(timezone.utc).isoformat(),
                   request_id=request.state.rid, route=getattr(route, "path", "other"),
                   status=response.status_code, version=manifest["version"],
                   run_id=manifest["run_id"], latency_ms=round((perf_counter() - start) * 1000, 3),
                   **request.state.fields)
        log.log(logging.WARNING if response.status_code >= 400 else logging.INFO,
                json.dumps(row, ensure_ascii=False))
        response.headers["X-Request-ID"] = request.state.rid
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc):
        return error(request, 422, "Передайте одно поле text, от 1 до 500 символов с русскими буквами без управляющих символов")

    @app.get("/health")
    def health():
        return {"status": "ok", "version": manifest["version"]}

    @app.get("/version")
    def version():
        return manifest

    @app.post("/predict", response_model=Prediction)
    def predict(payload: Ticket, request: Request):
        fields = request.state.fields
        fields["input_chars"] = len(payload.text)
        start = perf_counter()
        try:
            scores = model.predict_proba([payload.text])[0]
            idx = scores.argmax()
            label, score = str(model.classes_[idx]), round(float(scores[idx]), 6)
        except Exception as exc:
            fields["error_type"] = type(exc).__name__
            return error(request, 503, "Модель временно недоступна")
        finally:
            fields["inference_ms"] = round((perf_counter() - start) * 1000, 3)
        fields.update(label=label, score=score)
        return Prediction(label=label, score=score, version=manifest["version"],
                          request_id=request.state.rid, run_id=manifest["run_id"],
                          inference_ms=fields["inference_ms"])

    return app

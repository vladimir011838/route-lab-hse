"""Smoke-test живого HTTP, применим также к запущенному контейнеру."""
import argparse
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def call(base, route, payload=None):
    body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    req = Request(base + route, data=body, headers={"Content-Type": "application/json"})
    try:
        res = urlopen(req, timeout=4)
    except HTTPError as exc:
        res = exc
    with res:
        data = json.loads(res.read())
        rid = res.headers.get("X-Request-ID")
        assert rid and data.get("request_id", rid) == rid
        return res.status, data


def smoke(base, expected=None):
    for attempt in range(60):
        try:
            status, health = call(base, "/health")
            if status == 200 and health["status"] == "ok":
                break
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(0.5)
    else:
        raise RuntimeError("Сервис не готов")
    status, meta = call(base, "/version")
    assert status == 200 and meta["version"] == health["version"]
    if expected:
        assert meta["target"] == expected, meta
    checks = [
        ("Хочу заблокировать карту", "card"), ("Где мой перевод через СБП?", "transfer"),
        ("Забыл пароль от кабинета", "access"), ("Ставка по вкладу на год", "deposit"),
        ("  ", None), ("скрыто\x00текст", None), ("а" * 501, None),
    ]
    outputs = []
    for text, label in checks:
        status, result = call(base, "/predict", {"text": text})
        assert status == (200 if label else 422), result
        assert result["version"] == meta["version"]
        if label:
            assert result["label"] == label and result["run_id"] == meta["run_id"], result
        outputs.append({"http": status, **result})
    return {"health": health, "manifest": meta, "responses": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--expect")
    args = parser.parse_args()
    print(json.dumps(smoke(args.url, args.expect), ensure_ascii=False, indent=2))

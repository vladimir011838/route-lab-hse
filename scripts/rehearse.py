"""Два запуска Uvicorn, откат на предыдущую версию и сверка по HTTP."""
import csv
import json
import os
import socket
import subprocess
import sys
from pathlib import Path


from pipeline.core import ROOT, read, write
from scripts.monitor import summary
from scripts.smoke import call, smoke


def check_release(home, alias, expected, out, feedback):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, ROUTE_HOME=str(home), ROUTE_RELEASE=alias,
               ROUTE_LOG=str(out / "requests.jsonl"))
    process = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:create_app",
                                "--factory", "--no-access-log", "--port", str(port)],
                               env=env, cwd=ROOT)
    try:
        result = smoke(url, expected)
        for name in ("cases", "shift"):
            for line in (ROOT / f"eval/{name}.jsonl").read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                status, response = call(url, "/predict", {"text": row["text"]})
                if row["expected"] == "reject":
                    assert status == 422
                    continue
                assert status == 200 and result["manifest"]["run_id"] == response["run_id"]
                feedback.append([response["request_id"], row["expected"], row["id"]])
        write(out / f"{alias}.json", result)
        return result["manifest"]
    finally:
        process.terminate()
        process.wait(timeout=15)


def main():
    home = Path(os.getenv("ROUTE_HOME", ROOT / "work")).resolve()
    index = read(home / "releases/index.json")
    assert index["current"] == index["candidate"] and index["previous"] == index["stable"]
    out = home / "rehearsal" / index["current"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "requests.jsonl").write_text("")
    feedback = []
    first = check_release(home, "current", "candidate", out, feedback)
    second = check_release(home, "previous", "stable", out, feedback)
    assert first["run_id"] != second["run_id"]
    with (out / "feedback.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["request_id", "expected", "case_id"])
        writer.writerows(feedback)
    rows = [json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines()]
    stats = summary(rows, {r[0]: r[1] for r in feedback})
    write(out / "summary.json", stats)
    print(json.dumps(stats, indent=2))
    print("Проверены candidate и откат на stable. Каталог", out)


if __name__ == "__main__":
    main()

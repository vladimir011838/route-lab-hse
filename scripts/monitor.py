"""Сводка по версиям и запаздывающим оценкам оператора."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from sklearn.metrics import f1_score


def summary(rows, feedback=None):
    result = {}
    for version in sorted({r["version"] for r in rows}):
        events = [r for r in rows if r["version"] == version]
        preds = [r for r in events if r["route"] == "/predict"]
        good = [r for r in preds if r["status"] == 200]
        latency = sorted(r["latency_ms"] for r in good)
        rec = {"requests": len(events), "predict": len(preds),
               "http": dict(Counter(r["status"] for r in events)),
               "errors_5xx": sum(r["status"] >= 500 for r in events)}
        if good:
            rec.update(p50_ms=median(latency), p95_ms=latency[math.ceil(0.95 * len(good)) - 1],
                       median_inference_ms=median(r["inference_ms"] for r in good),
                       input_chars=sum(r["input_chars"] for r in good))
        if feedback:
            matched = [(feedback[r["request_id"]], r["label"]) for r in good if r["request_id"] in feedback]
            labels = ["card", "transfer", "access", "deposit"]
            if matched:
                y, pred = zip(*matched)
                score = f1_score(y, pred, labels=labels, average="macro", zero_division=0)
                usable = len(y) >= 50 and set(y) == set(labels)
                rec.update(reviewed=len(y), macro_f1=float(score),
                           quality=("investigate" if score < 0.8 else "ok") if usable else "small_sample")
        result[version] = rec
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--feedback", type=Path)
    args = parser.parse_args()
    rows = [json.loads(s) for s in args.log.read_text().splitlines() if s.strip()]
    feedback = {}
    if args.feedback:
        with args.feedback.open(encoding="utf-8") as f:
            feedback = {r["request_id"]: r["expected"] for r in csv.DictReader(f)}
    print(json.dumps(summary(rows, feedback), indent=2))

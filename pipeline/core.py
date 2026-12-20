"""Общий эксперимент для CLI, DVC, Airflow и ноутбука."""
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import yaml
from pydantic import ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import Pipeline

from app.schema import Ticket

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ("data/train.csv", "eval/cases.jsonl", "eval/shift.jsonl", "params.yaml")
TARGETS = ("baseline", "stable", "candidate", "fault")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def accepted(text):
    try:
        return Ticket(text=text).text
    except ValidationError:
        return None


def load_data(root=ROOT):
    cfg = yaml.safe_load((root / "params.yaml").read_text(encoding="utf-8"))
    labels = cfg["labels"]
    with (root / INPUTS[0]).open(encoding="utf-8", newline="") as f:
        train = list(csv.DictReader(f))

    def jsonl(name):
        return [json.loads(s) for s in (root / name).read_text(encoding="utf-8").splitlines()]

    cases, shift = jsonl(INPUTS[1]), jsonl(INPUTS[2])
    if Counter(r["label"] for r in train) != Counter(dict.fromkeys(labels, 20)):
        raise ValueError("В train-v1 требуется 20 примеров каждой очереди")
    ids, seen = set(), set()
    for row in train + cases + shift:
        if not row["id"] or row["id"] in ids:
            raise ValueError("Пустой или повторный ID")
        ids.add(row["id"])
        text = accepted(row["text"])
        if row.get("category") == "invalid":
            if row["expected"] != "reject":
                raise ValueError("Неверная разметка отказа")
            continue
        if not text or text.casefold() in seen:
            raise ValueError(f"Недопустимый вход или утечка между наборами: {row['id']}")
        seen.add(text.casefold())
    for rows, bad in [(cases, 4), (shift, 0)]:
        counts = Counter(row["expected"] for row in rows)
        if counts != Counter({**dict.fromkeys(labels, 4), "reject": bad}):
            raise ValueError("Неполная разметка eval")
        if any(r["category"] not in ("ordinary", "edge", "invalid") or
               (r["expected"] == "reject") != (r["category"] == "invalid") for r in rows):
            raise ValueError("Проверьте категории eval")
    return cfg, train, cases, shift


def train_model(cfg, train, target):
    features = cfg["features"]["candidate" if target == "fault" else target]
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=features["analyzer"],
                                  ngram_range=tuple(features["ngram_range"]))),
        ("lr", LogisticRegression(**cfg["model"])),
    ])
    swap = {"card": "transfer", "transfer": "card"} if target == "fault" else {}
    labels = [swap.get(row["label"], row["label"]) for row in train]
    model.fit([Ticket(text=r["text"]).text for r in train], labels)
    return model, features


def evaluate_set(model, cases, labels):
    results, truth, guesses = [], [], []
    invalid = rejected = 0
    for case in cases:
        text = accepted(case["text"])
        expected = case["expected"]
        if text is None:
            pred, score = "reject", None
        else:
            proba = model.predict_proba([text])[0]
            pred, score = str(model.classes_[proba.argmax()]), round(float(proba.max()), 6)
        if expected == "reject":
            invalid += 1
            rejected += pred == "reject"
        else:
            truth.append(expected)
            guesses.append(pred)
        results.append({"id": case["id"], "category": case["category"],
                        "expected": expected, "predicted": pred, "score": score,
                        "correct": expected == pred})
    recalls = recall_score(truth, guesses, labels=labels, average=None, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(truth, guesses)),
        "macro_f1": float(f1_score(truth, guesses, labels=labels, average="macro", zero_division=0)),
        "min_class_recall": float(min(recalls)), "valid_rejected": guesses.count("reject"),
        **{f"recall_{key}": float(r) for key, r in zip(labels, recalls)},
    }
    if invalid:
        metrics["invalid_recall"] = rejected / invalid
    return {"metrics": metrics, "cases": results, "labels": labels,
            "matrix": confusion_matrix(truth, guesses, labels=labels).tolist()}


def gate(metrics, thresholds):
    checks = {
        "macro_f1": metrics["macro_f1"] >= thresholds["min_macro_f1"],
        "recall": metrics["min_class_recall"] >= thresholds["min_class_recall"],
        "invalid": metrics["invalid_recall"] >= thresholds["invalid_recall"],
        "valid": metrics["valid_rejected"] == 0,
    }
    return {"passed": all(checks.values()), "checks": checks, "thresholds": thresholds}


def experiment(target, data):
    cfg, train, cases, shift = data
    model, features = train_model(cfg, train, target)
    primary = evaluate_set(model, cases, cfg["labels"])
    extra = evaluate_set(model, shift, cfg["labels"])
    return model, {"target": target, "features": features, "model": cfg["model"],
                   "n_features": len(model[0].vocabulary_), "eval": primary, "shift": extra,
                   "gate": gate(primary["metrics"], cfg["gate"])}


def compare(out):
    data = load_data()
    reports = {target: experiment(target, data)[1] for target in TARGETS}
    metrics = {k: {"macro_f1": v["eval"]["metrics"]["macro_f1"],
                   "shift_macro_f1": v["shift"]["metrics"]["macro_f1"],
                   "passed": int(v["gate"]["passed"])} for k, v in reports.items()}
    write(out / "comparison.json", reports)
    write(out / "metrics.json", metrics)
    return metrics

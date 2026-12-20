import shutil
import pytest

from pipeline.core import ROOT, INPUTS, experiment, gate, load_data, write
from pipeline.run import publish
from scripts.monitor import summary


def test_gate_at_threshold_and_below():
    limits = load_data()[0]["gate"]
    values = dict(macro_f1=0.8, min_class_recall=0.5, invalid_recall=1, valid_rejected=0)
    assert gate(values, limits)["passed"]
    for k, bad in dict(macro_f1=0.7999, min_class_recall=0.25, invalid_recall=0.75,
                       valid_rejected=1).items():
        assert not gate({**values, k: bad}, limits)["passed"]


def test_same_eval_and_control_failure():
    data = load_data()
    reports = [experiment(k, data)[1] for k in ("baseline", "stable", "candidate", "fault")]
    assert len({tuple(r["id"] for r in rep["eval"]["cases"]) for rep in reports}) == 1
    assert [r["gate"]["passed"] for r in reports] == [True, True, True, False]
    assert reports[2]["eval"]["metrics"]["macro_f1"] > reports[0]["eval"]["metrics"]["macro_f1"]


def test_leakage(tmp_path):
    for name in INPUTS:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    path = tmp_path / "data/train.csv"
    first_eval = load_data()[2][0]["text"]
    path.write_text(path.read_text().replace("Как перевыпустить банковскую карту", first_eval))
    with pytest.raises(ValueError, match="утечка"):
        load_data(tmp_path)


def test_no_publish_if_blocked(tmp_path):
    write(tmp_path / "gate.json", {"passed": False})
    with pytest.raises(SystemExit, match="запрещён"):
        publish(tmp_path, "fault")
    assert not (tmp_path / "published.json").exists()


def test_quality_alert_with_delayed_labels():
    rows = [{"request_id": str(i), "version": "r", "status": 200, "label": "card",
             "route": "/predict", "latency_ms": 8, "inference_ms": 1, "input_chars": 15}
            for i in range(52)]
    truth = {str(i): ["card", "transfer", "deposit", "access"][i % 4] for i in range(52)}
    assert summary(rows, truth)["r"]["quality"] == "investigate"
    assert summary(rows[:10], truth)["r"]["quality"] == "small_sample"

import json
import sys
from unittest.mock import Mock

import pytest

from dejargonizer import evaluate
from dejargonizer.evaluate import _evaluation_quality, evaluate_file


def test_no_accepted_test_rows(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text('{"split":"train"}\n{"split":"test","issues":["bad"]}\n')
    with pytest.raises(ValueError, match="No accepted test"):
        evaluate_file(path, "checkpoint")


def test_cli_only_scores_accepted_test_and_saves_aggregate_metrics(tmp_path, monkeypatch, capsys):
    path = tmp_path / "pairs.jsonl"
    result = tmp_path / "reports" / "scores.json"
    rows = [
        {"split": "train"}, {"split": "validation"}, {"source": "No split."},
        {"split": "test", "issues": ["bad"]},
        {"split": "test", "source": "We utilize 5 devices.", "target": "We use 5 devices."},
        {"split": "test", "source": "The next study.", "target": "Another study."},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    model = Mock()
    model.simplify.side_effect = ["We use 5 tools.", ""]
    monkeypatch.setattr(evaluate, "Dejargonizer", Mock(return_value=model))
    monkeypatch.setattr(evaluate, "sari_score", lambda details: 42 if len(details) == 2 else 0)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--device", "cpu", "--input", str(path), "--report", str(result)])
    evaluate.main()
    assert [c.args[0] for c in model.simplify.call_args_list] == [r["source"] for r in rows[-2:]]
    report = json.loads(result.read_text())
    assert set(report) == {"model", "reference", "sari", "accepted_pairs", "skipped_test_pairs",
                           "failed_predictions", "scored_pairs"}
    assert report["failed_predictions"] == report["skipped_test_pairs"] == 1
    assert report["sari"] == 42
    for key in ("model", "reference"):
        assert set(report[key]) == {"mean_metrics", "stddev_metrics", "metric_counts"}
        assert report[key]["mean_metrics"]["numbers_match"] == 1
        assert all(isinstance(v, (int, float)) or v is None
                   for group in report[key].values() for v in group.values())
    output = capsys.readouterr()
    assert "100%" in output.err
    assert "Reference" in output.out and "SARI: 42.00" in output.out


def test_evaluation_quality_reports_readability_reduction_and_numbers():
    class TextStat:
        @staticmethod
        def flesch_reading_ease(text):
            return 20.0 if "technical" in text else 60.0

    result = _evaluation_quality(
        ["The technical study found 42% improvement."],
        ["The study found 42% improvement."],
        ["The study found a 42% improvement."],
        TextStat,
    )

    assert result["readability_improvement"] == 40.0
    assert result["source_numbers_preserved_rate"] == 1.0
    assert result["prediction_word_reduction_percent"] > 0
    assert result["empty_prediction_rate"] == 0.0


def test_evaluation_quality_detects_empty_and_unchanged_predictions():
    class TextStat:
        @staticmethod
        def flesch_reading_ease(text):
            return 50.0

    result = _evaluation_quality(
        ["A technical sentence.", "Another source."],
        ["", "Another source."],
        ["A simple sentence.", "Another source."],
        TextStat,
    )

    assert result["empty_prediction_rate"] == 0.5
    assert result["unchanged_prediction_rate"] == 0.5


def test_evaluation_devices(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    assert evaluate.evaluation_devices("auto", 20) == [f"cuda:{i}" for i in range(4)]
    assert evaluate.evaluation_devices("cuda", 2) == ["cuda:0", "cuda:1"]
    assert evaluate.evaluation_devices("cpu", 20, 2) == ["cpu"]
    assert evaluate.evaluation_devices("auto", 20, 2) == [f"cuda:{i}" for i in range(4)] * 2
    assert evaluate.evaluation_devices("cuda", 5, 3)[4:] == ["cuda:0"]
    with pytest.raises(ValueError, match="workers-per-gpu"):
        evaluate.evaluation_devices("auto", 20, 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert evaluate.evaluation_devices("auto", 20) == ["cpu"]
    with pytest.raises(ValueError, match="no GPUs"):
        evaluate.evaluation_devices("cuda", 20)


@pytest.mark.parametrize("gpu_count, replicas", [(2, 1), (1, 2), (4, 2)])
def test_parallel_evaluation_preserves_pair_alignment(tmp_path, monkeypatch, gpu_count, replicas):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    path = tmp_path / "test.jsonl"
    rows = [{"split": "test", "source": f"Source {i}.", "target": f"Target {i}."}
            for i in range(9)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpu_count)
    monkeypatch.setattr(evaluate, "ProcessPoolExecutor", lambda **kw: ThreadPoolExecutor(1))
    calls = []
    released = Event()

    def generate(device, source, checkpoint):
        calls.append((device, source))
        if source == "Source 0.":
            assert released.wait(5)
        if source == "Source 2.":
            released.set()
        return source.replace("Source", "Target")

    def score(details):
        assert [d["source"] for d in details] == [r["source"] for r in rows]
        assert all(d["prediction"] == d["reference"] for d in details)
        return 100

    monkeypatch.setattr(evaluate, "_generate", generate)
    monkeypatch.setattr(evaluate, "sari_score", score)
    report = evaluate_file(path, "checkpoint", workers_per_gpu=replicas)
    assert sorted(s for _, s in calls) == sorted(row["source"] for row in rows)
    assert {device for device, _ in calls} == {f"cuda:{i}" for i in range(gpu_count)}
    assert report["scored_pairs"] == 9
    assert report["model"] == report["reference"]

import json

import pytest
import torch

from dejargonizer.evaluate_pairs import Pair, _pair_metrics, _print_summary, evaluate_pair_files
from dejargonizer.similarity import DEFAULT_SIMILARITY_MODEL


def test_pair_metrics_capture_easier_words_sentence_splits_and_preserved_numbers():
    pair = Pair(
        line_number=1,
        record_id="sample",
        source="We utilize a spectrometer at -2.5 °C, and subsequently record 25% more light.",
        target="We use a tool that measures light at −2.50 °C. Then we record 25 % more light.",
        issues=(),
    )

    metrics = _pair_metrics(pair, length_tolerance=0.5)

    assert metrics["easier_replacement_rate"] > 0
    assert metrics["rare_word_rate_drop"] > 0
    assert metrics["more_sentences"]
    assert metrics["target_words_per_sentence"] < metrics["source_words_per_sentence"]
    assert metrics["within_length_tolerance"]
    assert metrics["numbers_match"]
    assert metrics["missing_numbers"] == metrics["added_numbers"] == 0


def test_pair_metrics_distinguish_dropped_words_from_easier_replacements():
    pair = Pair(
        line_number=1,
        record_id=None,
        source="A cryogenic spectrometer measured 25% more light.",
        target="A spectrometer measured more light.",
        issues=(),
    )

    metrics = _pair_metrics(pair, length_tolerance=0.15)

    assert metrics["easier_replacement_rate"] == 0
    assert metrics["rare_word_deletion_rate"] > 0
    assert not metrics["within_length_tolerance"]
    assert not metrics["numbers_match"]
    assert metrics["missing_numbers"] == 1


def test_pair_summary_reports_sample_spread_for_numeric_metrics(tmp_path, capsys):
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(
        json.dumps({"source": source, "target": target}) + "\n"
        for source, target in (
            ("The study measured 20 signals.", "They measured the 20 signals."),
            ("The group measured changes.", "Changes measured."),
        )
    ))

    report = evaluate_pair_files([path])
    run = report["runs"][0]
    assert run["mean_metrics"]["target_source_word_ratio"] == 0.75
    assert run["stddev_metrics"]["target_source_word_ratio"] == pytest.approx(0.353553)
    assert run["stddev_metrics"]["source_number_retention"] is None
    assert run["metric_counts"]["source_number_retention"] == 1
    assert run["mean_metrics"]["within_length_tolerance"] == 0.5
    assert "within_length_tolerance" not in run["stddev_metrics"]

    _print_summary(report)
    assert "75.0% ± 35.4 pp" in capsys.readouterr().out


def test_pair_evaluation_scores_the_same_sources_across_models(tmp_path):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    common = "The study collected 400 samples."
    failed = "The second study recorded three measurements."

    def write_pairs(path, model, pairs):
        path.write_text("".join(
            json.dumps({
                "id": record_id, "split": "test", "source": source, "target": target,
                "label_model": model, "prompt_version": "v2",
                "issues": ["labeling_error"] if not target else [],
            }) + "\n"
            for record_id, source, target in pairs
        ))

    write_pairs(first, "first", [
        ("samples", common, "Researchers collected 400 samples."),
        ("measurements", failed, "The second study took three measurements."),
        ("unmatched", "An unrelated abstract.", "A different abstract."),
    ])
    write_pairs(second, "second", [
        ("measurements", failed, ""),
        ("samples", "The study collected  400 samples.", "Researchers collected samples."),
    ])

    report = evaluate_pair_files([first, second], split="test")

    assert report["shared_sources"] == 2
    assert report["shared_ids"] == 2
    assert report["shared_ids_with_different_sources"] == 0
    assert report["scored_sources"] == 1
    first_run, second_run = report["runs"]
    assert first_run["unmatched_sources"] == 1
    assert first_run["mean_metrics"]["numbers_match"] == 1
    assert second_run["mean_metrics"]["numbers_match"] == 0
    assert second_run["failed_shared_labels"] == 1
    assert first_run["pairs"][0]["id"] == second_run["pairs"][0]["id"] == "samples"
    assert first_run["pairs"][0]["source_hash"] != second_run["pairs"][0]["source_hash"]
    assert second_run["pairs"][0]["line_number"] == 2

    write_pairs(second, "second", [
        ("different", common, "Researchers collected samples."),
        ("another", failed, ""),
    ])
    with pytest.raises(ValueError, match="No record IDs are shared"):
        evaluate_pair_files([first, second], split="test")


def test_semantic_comparison_uses_original_text_once_for_all_runs(tmp_path, monkeypatch):
    source = "The study counted four stars."
    rewrites = ["The researchers counted four stars.", "The weather was rainy."]
    files = [tmp_path / "first.jsonl", tmp_path / "second.jsonl"]
    for path, target in zip(files, rewrites):
        path.write_text(json.dumps({"source": source, "target": target}) + "\n")

    encoder = object()
    calls = []

    def load_encoder(name):
        assert name == DEFAULT_SIMILARITY_MODEL
        return encoder

    def encode(model, texts):
        assert model is encoder
        calls.extend(texts)
        return torch.tensor([[0.0, 1.0] if text == rewrites[1] else [1.0, 0.0] for text in texts])

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", load_encoder)
    monkeypatch.setattr("dejargonizer.evaluate_pairs.encode_full_texts", encode)

    report = evaluate_pair_files(files, semantic=True, semantic_threshold=0.8)

    assert calls == [source, *rewrites]
    assert report["semantic_similarity"]["threshold"] == 0.8
    first, second = report["runs"]
    assert first["mean_metrics"]["semantic_similarity"] == 1
    assert second["mean_metrics"]["below_semantic_threshold"] == 1
    assert second["pairs"][0]["metrics"]["semantic_similarity"] == 0


def test_same_id_scores_against_each_runs_own_source(tmp_path, monkeypatch):
    files = [tmp_path / "first.jsonl", tmp_path / "second.jsonl"]
    for path, count in zip(files, [30, 40]):
        path.write_text(json.dumps({
            "id": "samples",
            "source": f"The study collected {count} samples.",
            "target": f"Researchers collected {count} samples.",
        }) + "\n")

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", lambda _: object())
    monkeypatch.setattr(
        "dejargonizer.evaluate_pairs.encode_full_texts",
        lambda model, texts: torch.tensor(
            [[1.0, 0.0] if "30" in text else [0.0, 1.0] for text in texts]
        ),
    )

    report = evaluate_pair_files(files, semantic=True)

    assert report["shared_ids_with_different_sources"] == 1
    assert report["scored_sources"] == 1
    for run in report["runs"]:
        assert run["pairs"][0]["source_text_differs"]
        assert run["mean_metrics"]["numbers_match"] == 1
        assert run["mean_metrics"]["semantic_similarity"] == 1

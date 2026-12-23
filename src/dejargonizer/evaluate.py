"""Evaluate simplification quality with overlap and readability metrics."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .evaluate_pairs import Pair, _pair_metrics, metric_rows, print_metric_table, summarize_metrics
from .inference import Dejargonizer
from .similarity import (
    DEFAULT_SIMILARITY_MODEL, DEFAULT_SIMILARITY_THRESHOLD,
    encode_full_texts, paired_cosine_similarity,
)

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[./%-][A-Za-z0-9]+)*")
_NUMBER_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?%?")


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_PATTERN.findall(text)}


def _numbers(text: str) -> list[str]:
    return _NUMBER_PATTERN.findall(text)


def _jaccard(left: str, right: str) -> float:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens and not right_tokens:
        return 1.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _evaluation_quality(
    sources: list[str],
    predictions: list[str],
    references: list[str],
    textstat: Any,
) -> dict[str, float]:
    source_words = [len(_tokens(text)) for text in sources]
    prediction_words = [len(_tokens(text)) for text in predictions]
    reference_words = [len(_tokens(text)) for text in references]
    source_readability = [
        textstat.flesch_reading_ease(text) for text in sources
    ]
    prediction_readability = [
        textstat.flesch_reading_ease(text) for text in predictions
    ]
    number_scores = []
    for source, prediction in zip(sources, predictions):
        source_numbers = _numbers(source)
        prediction_numbers = _numbers(prediction)
        prediction_counts = {number: prediction_numbers.count(number) for number in set(prediction_numbers)}
        preserved = sum(
            min(source_numbers.count(number), prediction_counts.get(number, 0))
            for number in set(source_numbers)
        )
        number_scores.append(preserved / len(source_numbers) if source_numbers else 1.0)

    return {
        "source_readability": sum(source_readability) / len(sources),
        "prediction_readability": sum(prediction_readability) / len(predictions),
        "reference_readability": sum(
            textstat.flesch_reading_ease(text) for text in references
        ) / len(references),
        "readability_improvement": (
            sum(prediction_readability) - sum(source_readability)
        ) / len(sources),
        "average_source_words": sum(source_words) / len(sources),
        "average_prediction_words": sum(prediction_words) / len(predictions),
        "average_reference_words": sum(reference_words) / len(references),
        "prediction_word_reduction_percent": (
            sum(
                (source - prediction) / source * 100
                for source, prediction in zip(source_words, prediction_words)
                if source
            ) / sum(bool(source) for source in source_words)
        ),
        "average_source_prediction_overlap": sum(
            _jaccard(source, prediction)
            for source, prediction in zip(sources, predictions)
        ) / len(sources),
        "average_reference_prediction_overlap": sum(
            _jaccard(reference, prediction)
            for reference, prediction in zip(references, predictions)
        ) / len(references),
        "source_numbers_preserved_rate": sum(number_scores) / len(number_scores),
        "empty_prediction_rate": sum(not prediction.strip() for prediction in predictions)
        / len(predictions),
        "unchanged_prediction_rate": sum(
            source.strip().casefold() == prediction.strip().casefold()
            for source, prediction in zip(sources, predictions)
        ) / len(predictions),
    }


def read_test_pairs(path: Path) -> tuple[list[Pair], int]:
    pairs = []
    skipped = 0
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "test":
                continue
            if row.get("issues"):
                skipped += 1
                continue
            if not all(isinstance(row.get(k), str) for k in ("source", "target")):
                raise ValueError(f"{path}:{number}: expected source and target strings")
            pair = Pair(number, row.get("id"), row["source"], row["target"], ())
            if not pair.usable:
                skipped += 1
                continue
            pairs.append(pair)
    if not pairs:
        raise ValueError("No accepted test examples found")
    return pairs, skipped


def add_similarity(details: list[dict], device: str, threshold: float) -> None:
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(DEFAULT_SIMILARITY_MODEL, device=device)
    with tqdm(total=len(details), desc="Semantic similarity", unit="pair") as progress:
        for offset in range(0, len(details), 32):
            batch = details[offset:offset + 32]
            originals = encode_full_texts(encoder, [item["source"] for item in batch])
            for key in ("prediction", "reference"):
                targets = encode_full_texts(encoder, [item[key] for item in batch])
                for item, score in zip(batch, paired_cosine_similarity(originals, targets)):
                    item[key + "_metrics"].update(
                        semantic_similarity=score, below_semantic_threshold=score < threshold
                    )
            progress.update(len(batch))


def summarize(details: list[dict], key: str) -> dict:
    values = {}
    for item in details:
        for name, value in item[key].items():
            scores = values.setdefault(name, [])
            if value is not None:
                scores.append(value)
    return summarize_metrics(values)


def sari_score(details: list[dict]) -> float:
    import evaluate

    return evaluate.load("sari", keep_in_memory=True).compute(
        sources=[item["source"] for item in details],
        predictions=[item["prediction"] for item in details],
        references=[[item["reference"]] for item in details],
    )["sari"]


def evaluate_file(
    input_path: str | Path,
    checkpoint: str | Path,
    *,
    device: str = "auto",
    length_tolerance: float = 0.2,
    semantic: bool = False,
    semantic_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    if not 0 <= length_tolerance <= 1 or not 0 <= semantic_threshold <= 1:
        raise ValueError("Length tolerance and semantic threshold must be between 0 and 1")
    pairs, skipped = read_test_pairs(Path(input_path))
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {checkpoint} on {device} for {len(pairs):,} test pairs", flush=True)
    model = Dejargonizer(checkpoint, device=device)
    details = []
    for pair in tqdm(pairs, desc="Generating and scoring test predictions", unit="pair"):
        prediction = model.simplify(pair.source).strip()
        generated = replace(pair, target=prediction)
        usable = generated.usable
        details.append({
            "source": pair.source,
            "reference": pair.target, "prediction": prediction, "usable": usable,
            "prediction_metrics": _pair_metrics(generated, length_tolerance) if usable else {},
            "reference_metrics": _pair_metrics(pair, length_tolerance) if usable else {},
        })
    del model
    matched = [item for item in details if item["usable"]]
    report = {
        "accepted_pairs": len(details), "skipped_test_pairs": skipped,
        "scored_pairs": len(matched), "failed_predictions": len(details) - len(matched),
    }
    if semantic and matched:
        add_similarity(matched, device, semantic_threshold)
    report["model"] = summarize(matched, "prediction_metrics")
    report["reference"] = summarize(matched, "reference_metrics")
    print("Scoring SARI against all accepted test references…", flush=True)
    try:
        report["sari"] = sari_score(details)
    except (OSError, ImportError, ConnectionError, ValueError) as error:
        report["sari"] = None
        print(f"SARI unavailable: {error}", file=sys.stderr)
    return report


def print_summary(report: dict, length_percent: float, threshold: float) -> None:
    print(f"\nTest pairs: {report['accepted_pairs']:,} accepted, "
          f"{report['skipped_test_pairs']:,} flagged or unusable")
    print(f"Matched comparison: {report['scored_pairs']:,} pairs, "
          f"{report['failed_predictions']:,} empty or unusable predictions")
    sari = report["sari"]
    print(f"SARI: {sari:.2f}" if sari is not None else "SARI: unavailable")
    options = {"length_tolerance_percent": length_percent}
    if "semantic_similarity" in report["model"]["mean_metrics"]:
        options["semantic_similarity"] = {"threshold": threshold}
    rows = metric_rows(options) + (("Unchanged word sequence", ("unchanged_word_sequence",), "p"),)
    print_metric_table([["Metric", "Model", "Reference"]], rows,
                       [report["model"], report["reference"]])


def main(*, default_input: str = "data/labeled/pilot.jsonl") -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on accepted test pairs only.")
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument("--checkpoint", default="artifacts/t5-small-pilot")
    parser.add_argument("--report", type=Path, default=Path("artifacts/test-evaluation.json"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu", "mps"), default="auto")
    parser.add_argument("--length-tolerance", type=float, default=20, help="Length tolerance in percent")
    parser.add_argument("--semantic", action="store_true", help="Compare meaning with MiniLM")
    parser.add_argument("--semantic-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD)
    args = parser.parse_args()
    try:
        if args.input.resolve() == args.report.resolve():
            raise ValueError("Report must be different from the input file")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        report = evaluate_file(
            args.input, args.checkpoint, device=args.device,
            length_tolerance=args.length_tolerance / 100,
            semantic=args.semantic, semantic_threshold=args.semantic_threshold,
        )
        with args.report.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, ensure_ascii=False, allow_nan=False)
            file.write("\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print_summary(report, args.length_tolerance, args.semantic_threshold)
    print(f"\nSaved test report to {args.report}")


def pilot_main() -> None:
    main(default_input="data/combined/pilot.jsonl")


if __name__ == "__main__":
    main()

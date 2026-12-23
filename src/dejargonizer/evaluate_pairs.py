"""Compare generated simplification pairs on matched records."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

import textstat
from wordfreq import zipf_frequency

from .quality import split_sentences
from .similarity import (
    DEFAULT_SIMILARITY_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    encode_full_texts,
    paired_cosine_similarity,
)

RARE_WORD_ZIPF = 4.0
EASIER_EDIT_MIN_GAIN = 0.5
WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
CITATION_RE = re.compile(r"\\(?:cite[a-z]*|ref|label)(?:\[[^\]]*\])*\{[^}]*\}")
LATEX_COMMAND_RE = re.compile(r"\\[A-Za-z]+")
NUMBER_RE = re.compile(
    r"(?<![\w.])([+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?)([ \t]*%)?"
)

MatchKey = tuple[str, str]


@dataclass(frozen=True)
class Pair:
    line_number: int
    record_id: str | None
    source: str
    target: str
    issues: tuple[str, ...]

    @property
    def source_hash(self) -> str:
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()

    @property
    def usable(self) -> bool:
        return (
            "labeling_error" not in self.issues
            and bool(WORD_RE.search(_plain_text(self.source)))
            and bool(WORD_RE.search(_plain_text(self.target)))
        )


def _read_runs(path: Path, split: str | None) -> dict[tuple[str, str], dict[MatchKey, Pair]]:
    runs: dict[tuple[str, str], dict[MatchKey, Pair]] = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            if split is not None and row.get("split") != split:
                continue
            source, target = row.get("source"), row.get("target")
            issues = row.get("issues", [])
            if not isinstance(source, str) or not source.strip():
                raise ValueError(f"{path}:{line_number}: expected a nonempty source string")
            if not isinstance(target, str):
                raise ValueError(f"{path}:{line_number}: expected a target string")
            if not isinstance(issues, list) or not all(isinstance(issue, str) for issue in issues):
                raise ValueError(f"{path}:{line_number}: expected issues to be a list of strings")

            model, prompt_version = row.get("label_model"), row.get("prompt_version")
            run_key = (str(model or "unknown"), str(prompt_version or "unknown"))
            pairs = runs.setdefault(run_key, {})
            raw_id = row.get("id")
            record_id = str(raw_id).strip() if raw_id is not None else ""
            pair = Pair(
                line_number, record_id or None,
                source, target, tuple(issues),
            )
            key = ("id", record_id) if record_id else ("source_hash", pair.source_hash)
            previous = pairs.setdefault(key, pair)
            if previous.source != source or previous.target != target or previous.issues != pair.issues:
                identity = f"ID {record_id!r}" if record_id else "source text"
                raise ValueError(
                    f"{path}:{line_number}: conflicting labels for the same {identity} "
                    f"and model/prompt (first seen on line {previous.line_number})"
                )
    if not runs:
        raise ValueError(f"{path}: no pairs found for the requested split")
    return runs


def _plain_text(text: str) -> str:
    return LATEX_COMMAND_RE.sub(" ", CITATION_RE.sub(" ", text)).strip()


def _words(text: str) -> list[str]:
    return WORD_RE.findall(text.casefold().replace("’", "'"))


@lru_cache(maxsize=65_536)
def _word_frequency(word: str) -> float:
    return zipf_frequency(word, "en")


def _numbers(text: str) -> Counter[tuple[Decimal, bool]]:
    numbers: Counter[tuple[Decimal, bool]] = Counter()
    for value, percent in NUMBER_RE.findall(CITATION_RE.sub(" ", text)):
        try:
            number = Decimal(value.replace(",", "").replace("−", "-"))
        except InvalidOperation:
            continue
        numbers[number, bool(percent)] += 1
    return numbers


def _lexical_metrics(
    source: list[str], target: list[str], alignment: SequenceMatcher
) -> dict[str, float | None]:
    source_rare = Counter(word for word in source if _word_frequency(word) < RARE_WORD_ZIPF)
    target_rare = Counter(word for word in target if _word_frequency(word) < RARE_WORD_ZIPF)
    removals = source_rare - target_rare
    easier_edits: Counter[str] = Counter()
    deletions: Counter[str] = Counter()
    for tag, start, end, target_start, target_end in alignment.get_opcodes():
        if tag not in ("delete", "replace"):
            continue
        rare_words = [word for word in source[start:end] if word in removals]
        if not rare_words:
            continue
        if tag == "delete":
            deletions.update(rare_words)
        elif fmean(_word_frequency(word) for word in target[target_start:target_end]) >= (
            fmean(_word_frequency(word) for word in rare_words) + EASIER_EDIT_MIN_GAIN
        ):
            easier_edits.update(rare_words)

    replaced = easier_edits & removals
    deleted = deletions & (removals - replaced)
    rare_count = sum(source_rare.values())
    source_rate = rare_count / len(source)
    target_rate = sum(target_rare.values()) / len(target)
    return {
        "source_rare_word_rate": source_rate,
        "target_rare_word_rate": target_rate,
        "rare_word_rate_drop": source_rate - target_rate,
        "mean_word_zipf_gain": (
            fmean(_word_frequency(word) for word in target)
            - fmean(_word_frequency(word) for word in source)
        ),
        "easier_replacement_rate": sum(replaced.values()) / rare_count if rare_count else None,
        "rare_word_deletion_rate": sum(deleted.values()) / rare_count if rare_count else None,
    }


def _pair_metrics(pair: Pair, length_tolerance: float) -> dict[str, Any]:
    source = _plain_text(pair.source)
    target = _plain_text(pair.target)
    source_words, target_words = _words(source), _words(target)
    source_count, target_count = len(source_words), len(target_words)
    source_sentences, target_sentences = split_sentences(source), split_sentences(target)
    source_sentence_words = Counter(tuple(_words(sentence)) for sentence in source_sentences)
    target_sentence_words = Counter(tuple(_words(sentence)) for sentence in target_sentences)
    copied_sentences = sum((source_sentence_words & target_sentence_words).values())
    alignment = SequenceMatcher(None, source_words, target_words, autojunk=False)
    word_ratio = target_count / source_count
    length_deviation = abs(target_count - source_count) / source_count
    source_numbers, target_numbers = _numbers(pair.source), _numbers(pair.target)
    source_number_count = sum(source_numbers.values())
    return {
        **_lexical_metrics(source_words, target_words, alignment),
        "word_edit_rate": 1 - alignment.ratio(),
        "unchanged_word_sequence": source_words == target_words,
        "source_words": source_count,
        "target_words": target_count,
        "target_source_word_ratio": word_ratio,
        "absolute_word_length_deviation": length_deviation,
        "within_length_tolerance": length_deviation <= length_tolerance,
        "source_sentence_count": len(source_sentences),
        "target_sentence_count": len(target_sentences),
        "more_sentences": len(target_sentences) > len(source_sentences),
        "fewer_sentences": len(target_sentences) < len(source_sentences),
        "source_words_per_sentence": source_count / len(source_sentences),
        "target_words_per_sentence": target_count / len(target_sentences),
        "copied_source_sentence_rate": copied_sentences / len(source_sentences),
        "flesch_reading_ease_gain": (
            textstat.flesch_reading_ease(target) - textstat.flesch_reading_ease(source)
        ),
        "numbers_match": source_numbers == target_numbers if source_numbers or target_numbers else None,
        "source_number_retention": (
            sum((source_numbers & target_numbers).values()) / source_number_count
            if source_number_count else None
        ),
        "missing_numbers": sum((source_numbers - target_numbers).values()),
        "added_numbers": sum((target_numbers - source_numbers).values()),
    }


def summarize_metrics(metric_values: dict[str, list[float]]) -> dict[str, Any]:
    return {
        "mean_metrics": {
            name: round(fmean(values), 6) if values else None
            for name, values in metric_values.items()
        },
        "stddev_metrics": {
            name: round(stdev(values), 6) if len(values) > 1 else None
            for name, values in metric_values.items()
            if values and not isinstance(values[0], bool)
        },
        "metric_counts": {name: len(values) for name, values in metric_values.items()},
    }


def evaluate_pair_files(
    paths: list[Path],
    *,
    split: str | None = None,
    length_tolerance: float = 0.2,
    semantic: bool = False,
    semantic_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """Score labels from each file/model/prompt group on a common comparison set."""
    if not paths:
        raise ValueError("Provide at least one pair file")
    if not 0 <= length_tolerance <= 1:
        raise ValueError("Length tolerance must be between 0 and 100 percent")
    if not 0 <= semantic_threshold <= 1:
        raise ValueError("Semantic threshold must be between 0 and 1")

    runs = [
        (path, model, version, pairs)
        for path in paths
        for (model, version), pairs in _read_runs(path, split).items()
    ]
    shared_records = set(runs[0][3])
    for _, _, _, pairs in runs[1:]:
        shared_records.intersection_update(pairs)
    if not shared_records:
        counts = "\n".join(
            f"  {path} ({model}, {version}) has "
            f"{sum(kind == 'id' for kind, _ in pairs):,} IDs across {len(pairs):,} records"
            for path, model, version, pairs in runs
        )
        raise ValueError(
            "No record IDs are shared across all runs, and no ID-less source texts match. "
            "Compare labels generated from the same inputs.\n" + counts
        )

    shared_keys = [key for key in runs[0][3] if key in shared_records]
    scored_keys = [
        key for key in shared_keys if all(pairs[key].usable for _, _, _, pairs in runs)
    ]
    differing_sources = {
        key for key in shared_keys
        if key[0] == "id" and len({" ".join(pairs[key].source.split()) for _, _, _, pairs in runs}) > 1
    }
    encoder = None
    source_embeddings = None
    source_indices = {}
    if semantic and scored_keys:
        from sentence_transformers import SentenceTransformer

        print(f"Loading semantic similarity encoder {DEFAULT_SIMILARITY_MODEL}", flush=True)
        encoder = SentenceTransformer(DEFAULT_SIMILARITY_MODEL)
        originals = list(dict.fromkeys(pairs[key].source for _, _, _, pairs in runs for key in scored_keys))
        source_indices = {source: index for index, source in enumerate(originals)}
        print(f"Encoding {len(originals):,} original texts", flush=True)
        source_embeddings = encode_full_texts(encoder, originals)

    entries = []
    for path, model, version, pairs in runs:
        usable = sum(pairs[key].usable for key in shared_keys)
        issues = Counter(issue for key in shared_keys for issue in set(pairs[key].issues))
        semantic_scores = []
        if encoder is not None and source_embeddings is not None:
            print(f"Scoring semantic similarity for {path} ({model}, {version})", flush=True)
            target_embeddings = encode_full_texts(encoder, [pairs[key].target for key in scored_keys])
            indices = [source_indices[pairs[key].source] for key in scored_keys]
            semantic_scores = paired_cosine_similarity(source_embeddings[indices], target_embeddings)

        details = []
        metric_values: dict[str, list[float]] = {}
        for index, key in enumerate(scored_keys):
            pair = pairs[key]
            metrics = _pair_metrics(pair, length_tolerance)
            if semantic_scores:
                score = semantic_scores[index]
                metrics["semantic_similarity"] = score
                metrics["below_semantic_threshold"] = score < semantic_threshold
            details.append({
                "source_hash": pair.source_hash, "id": pair.record_id, "line_number": pair.line_number,
                "source_text_differs": key in differing_sources,
                "issues": pair.issues, "metrics": metrics,
            })
            for name, value in metrics.items():
                values = metric_values.setdefault(name, [])
                if value is not None:
                    values.append(value)
        entries.append({
            "input": str(path),
            "model": model,
            "prompt_version": version,
            "sources_in_run": len(pairs),
            "unmatched_sources": len(pairs) - len(shared_keys),
            "usable_shared_labels": usable,
            "failed_shared_labels": len(shared_keys) - usable,
            "issue_counts": dict(issues),
            **summarize_metrics(metric_values),
            "pairs": details,
        })
    report = {
        "split": split,
        "length_tolerance_percent": 100 * length_tolerance,
        "rare_word_zipf_threshold": RARE_WORD_ZIPF,
        "shared_sources": len(shared_keys),
        "shared_ids": sum(kind == "id" for kind, _ in shared_keys),
        "shared_ids_with_different_sources": len(differing_sources),
        "scored_sources": len(scored_keys),
        "runs": entries,
    }
    if semantic:
        report["semantic_similarity"] = {
            "model": DEFAULT_SIMILARITY_MODEL,
            "threshold": semantic_threshold,
        }
    return report


def _format_metric(mean: float | None, deviation: float | None, style: str) -> str:
    if mean is None:
        return "n/a"
    if style == "p":
        return f"{mean:.1%}" if deviation is None else f"{mean:.1%} ± {deviation * 100:.1f} pp"
    formatted = format(mean, style)
    if deviation is not None:
        formatted += f" ± {format(deviation, style.lstrip('+'))}"
    return formatted


def metric_rows(report: dict[str, Any]):
    rows = (
        ("Rare words (source → label)", ("source_rare_word_rate", "target_rare_word_rate"), "p"),
        ("Rare words in easier edits", ("easier_replacement_rate",), "p"),
        ("Rare words in deletion spans", ("rare_word_deletion_rate",), "p"),
        ("Words per sentence (source → label)", ("source_words_per_sentence", "target_words_per_sentence"), ".1f"),
        ("More sentences", ("more_sentences",), "p"),
        ("Copied source sentences", ("copied_source_sentence_rate",), "p"),
        ("Label length vs. source", ("target_source_word_ratio",), "p"),
        (f"Within ±{report['length_tolerance_percent']:g}% of source length", ("within_length_tolerance",), "p"),
        ("Source numbers retained", ("source_number_retention",), "p"),
        ("Exact numeric match", ("numbers_match",), "p"),
        ("Flesch reading ease gain", ("flesch_reading_ease_gain",), "+.1f"),
    )
    if semantic := report.get("semantic_similarity"):
        rows += (
            ("Semantic similarity to source", ("semantic_similarity",), ".3f"),
            (f"Semantic similarity below {semantic['threshold']:g}", ("below_semantic_threshold",), "p"),
        )
    return rows


def _print_summary(report: dict[str, Any]) -> None:
    print(
        f"Scored {report['scored_sources']:,} of {report['shared_sources']:,} matched records "
        "with usable labels in every run."
    )
    if differing := report["shared_ids_with_different_sources"]:
        print(f"Warning: {differing:,} matching IDs have different source text across runs. "
              "Scores use the original text from each run.")
    rows = metric_rows(report)
    runs = report["runs"]
    print()
    for index, run in enumerate(runs, start=1):
        print(f"Run {index}  {run['input']} ({run['model']}, {run['prompt_version']})")
    table = [
        ["Metric", *(f"Run {index}" for index in range(1, len(runs) + 1))],
        ["Failed or empty labels", *(f"{run['failed_shared_labels']:,}" for run in runs)],
        ["Unmatched sources", *(f"{run['unmatched_sources']:,}" for run in runs)],
    ]
    print_metric_table(table, rows, runs)


def print_metric_table(table, rows, runs):
    for label, names, style in rows:
        row = [label]
        for run in runs:
            values = [
                _format_metric(run["mean_metrics"].get(name), run["stddev_metrics"].get(name), style)
                for name in names
            ]
            row.append(" → ".join(values))
        table.append(row)

    widths = [max(map(len, column)) for column in zip(*table)]
    print()
    for row in table:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())
    if any(value is not None for run in runs for value in run["stddev_metrics"].values()):
        print("\n± shows sample standard deviation across pairs. pp means percentage points.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generated source/target pairs.")
    parser.add_argument("pairs", nargs="+", type=Path, help="Generated JSONL pair files")
    parser.add_argument("--split", choices=("train", "validation", "test"), help="Score only this split")
    parser.add_argument(
        "--length-tolerance", type=float, default=20,
        help="Allowed percentage difference from source length (default: %(default)s)",
    )
    parser.add_argument("--report", type=Path, help="Write a JSON report with per-pair scores")
    parser.add_argument("--semantic", action="store_true", help="Score semantic similarity to the original")
    parser.add_argument(
        "--semantic-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD,
        help="Flag semantic scores below this value (default: %(default)s)",
    )
    args = parser.parse_args()

    try:
        if args.report and args.report.resolve() in {path.resolve() for path in args.pairs}:
            raise ValueError("The report path must be different from the input files")
        report = evaluate_pair_files(
            args.pairs, split=args.split, length_tolerance=args.length_tolerance / 100,
            semantic=args.semantic, semantic_threshold=args.semantic_threshold,
        )
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("w", encoding="utf-8") as file:
                json.dump(report, file, ensure_ascii=False, indent=2)
                file.write("\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")

    _print_summary(report)
    if args.report:
        print(f"\nWrote per-pair report to {args.report}")


if __name__ == "__main__":
    main()

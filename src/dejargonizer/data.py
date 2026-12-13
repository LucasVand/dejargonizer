"""Bounded, streaming-only acquisition and preparation of arXiv abstracts."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import DEFAULT_MAX_TOKENS


def _text(record: dict[str, Any]) -> str:
    for key in ("abstract", "text", "content"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    raise KeyError("Could not find a non-empty abstract/text/content field")


def _stable_id(record: dict[str, Any], text: str) -> str:
    for key in ("id", "paper_id", "arxiv_id"):
        if record.get(key) is not None:
            return str(record[key])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _sentences(text: str) -> list[str]:
    """Split ordinary prose without downloading or requiring a full NLP model."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if part.strip()]


def _quota_targets(sample_size: int, percentages: Sequence[float]) -> list[int]:
    if len(percentages) != 9 or not all(0 <= value <= 100 for value in percentages):
        raise ValueError("quota percentages must contain 9 values between 0 and 100")
    if abs(sum(percentages) - 100) > 0.01:
        raise ValueError("quota percentages must total 100")
    raw = [sample_size * value / 100 for value in percentages]
    targets = [int(value) for value in raw]
    for index in sorted(range(9), key=lambda item: raw[item] - targets[item], reverse=True):
        if sum(targets) >= sample_size:
            break
        targets[index] += 1
    return targets


def _select_quota_chunk(
    record: dict[str, Any],
    max_sentences: int,
    remaining: list[int],
) -> dict[str, Any] | None:
    sentences = _sentences(record["source"])
    eligible_lengths = [length for length in range(1, max_sentences + 1) if len(sentences) >= length]
    eligible_categories = [length - 1 for length in eligible_lengths] + [8]
    category = max(eligible_categories, key=lambda item: remaining[item])
    if remaining[category] <= 0:
        return None
    if category == 8:
        return {
            **record,
            "id": f"{record['id']}:full",
            "metadata": {
                **record.get("metadata", {}),
                "parent_id": record["id"],
                "chunk_start": 1,
                "chunk_end": len(sentences),
                "chunk_sentences": len(sentences),
                "quota_category": 8,
            },
        }
    length = category + 1
    start = (int(hashlib.sha256(record["id"].encode()).hexdigest(), 16) % (len(sentences) - length + 1))
    return {
        **record,
        "id": f"{record['id']}:s{start + 1}-{start + length}",
        "source": " ".join(sentences[start:start + length]),
        "metadata": {
            **record.get("metadata", {}),
            "parent_id": record["id"],
            "chunk_start": start + 1,
            "chunk_end": start + length,
            "chunk_sentences": length,
            "quota_category": category,
        },
    }


def stream_pilot(
    *,
    dataset: str,
    split: str,
    revision: str | None,
    sample_size: int,
    max_scan_records: int,
    max_source_tokens: int,
    min_words: int,
    max_words: int,
    seed: int,
    shuffle_buffer: int,
    offset: int = 0,
    max_sentences: int = 8,
    quota_percentages: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Return a bounded sample from a bounded scan of a streamed dataset."""
    if offset < 0:
        raise ValueError("--offset must be non-negative")
    if sample_size < 1 or max_scan_records < sample_size:
        raise ValueError("--sample-size must be positive and no greater than --max-scan-records")
    if max_source_tokens < 1 or not 0 <= min_words <= max_words:
        raise ValueError("word limits must be ordered and --max-source-tokens must be positive")
    if shuffle_buffer < 1:
        raise ValueError("--shuffle-buffer must be positive")
    if not 1 <= max_sentences <= 8:
        raise ValueError("--max-sentences must be between 1 and 8")
    remaining = (
        _quota_targets(sample_size, quota_percentages)
        if quota_percentages is not None
        else []
    )

    from datasets import load_dataset

    stream = load_dataset(dataset, split=split, revision=revision, streaming=True)
    if hasattr(stream, "shuffle"):
        stream = stream.shuffle(seed=seed, buffer_size=shuffle_buffer)

    selected: list[dict[str, Any]] = []
    eligible_count = 0
    word_limit = min(max_words, max_source_tokens)
    max_scan = max_scan_records
    progress_interval = max(1, min(100, max_scan // 20))
    print(
        f"Streaming dataset: selecting {sample_size} records; "
        f"scan limit={max_scan}",
        flush=True,
    )
    window = itertools.islice(stream, offset, offset + max_scan)
    for scanned, record in enumerate(window, start=1):
        try:
            text = _text(record)
        except KeyError:
            if scanned % progress_interval == 0:
                print(
                    f"Progress: scanned {scanned}/{max_scan}; "
                    f"eligible {eligible_count}; selected {len(selected)}/{sample_size}",
                    flush=True,
                )
            continue
        word_count = len(text.split())
        if not min_words <= word_count <= word_limit:
            if scanned % progress_interval == 0:
                print(
                    f"Progress: scanned {scanned}/{max_scan}; "
                    f"eligible {eligible_count}; selected {len(selected)}/{sample_size}",
                    flush=True,
                )
            continue
        eligible_count += 1
        base_record = {
            "id": _stable_id(record, text),
            "source": text,
            "metadata": {
                key: record[key]
                for key in ("title", "categories", "authors")
                if key in record
            },
        }
        if remaining:
            chunk = _select_quota_chunk(base_record, max_sentences, remaining)
            if chunk is None:
                continue
            selected.append(chunk)
            category = chunk["metadata"]["quota_category"]
            remaining[category] -= 1
        else:
            selected.append(base_record)
        if scanned % progress_interval == 0 or len(selected) >= sample_size:
            print(
                f"Progress: scanned {scanned}/{max_scan}; "
                f"eligible {eligible_count}; selected {len(selected)}/{sample_size}",
                flush=True,
            )
        if len(selected) >= sample_size:
            break
    if not selected:
        raise RuntimeError("No eligible records found within max_scan_records")
    print(
        f"Stream complete: scanned {scanned} records; "
        f"selected {len(selected)} records",
        flush=True,
    )
    return selected


def split_records(records: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Assign deterministic splits without duplicating source records."""
    records = list(records)
    random.Random(seed).shuffle(records)
    n = len(records)
    for index, record in enumerate(records):
        fraction = index / n
        record["split"] = "train" if fraction < 0.8 else "validation" if fraction < 0.9 else "test"
    return records


def write_pilot(
    records: Iterable[dict[str, Any]],
    output_dir: str | Path,
    *,
    dataset: str,
    revision: str | None,
    max_scan_records: int,
    offset: int,
    seed: int,
) -> Path:
    records = list(records)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "interim" / "pilot.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    record_count = len(records)
    manifest = output / "interim" / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "revision": revision,
                "sample_size": record_count,
                "max_scan_records": max_scan_records,
                "offset": offset,
                "seed": seed,
            },
            indent=2,
        )
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream and sample arXiv abstracts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", default="common-pile/arxiv_abstracts", help="Dataset name")
    parser.add_argument("--split", default="train", help="Upstream dataset split to stream")
    parser.add_argument("--revision", default="main", help="Upstream dataset revision")
    parser.add_argument("--output-dir", default="data", help="Directory for interim output")
    parser.add_argument("--offset", type=int, default=200_000, help="Stream records to skip")
    parser.add_argument("--sample-size", type=int, default=20_000, help="Maximum records to keep")
    parser.add_argument(
        "--max-scan-records", type=int, default=200_000, help="Maximum records to scan after offset"
    )
    parser.add_argument(
        "--max-source-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Approximate word-based token limit",
    )
    parser.add_argument("--min-words", type=int, default=50, help="Minimum words per abstract")
    parser.add_argument("--max-words", type=int, default=500, help="Maximum words per abstract")
    parser.add_argument("--seed", type=int, default=42, help="Seed for shuffling and local splits")
    parser.add_argument(
        "--shuffle-buffer", type=int, default=1000, help="Streaming shuffle buffer size"
    )
    parser.add_argument(
        "--chunks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply sentence-length quotas",
    )
    parser.add_argument(
        "--max-sentences", type=int, default=8, help="Maximum sentences in a partial abstract"
    )
    parser.add_argument(
        "--quota-percentages",
        type=float,
        nargs=9,
        default=[11.11] * 8 + [11.12],
        metavar="PCT",
        help="Percentages for lengths 1 through 8 and full abstracts, in that order",
    )
    args = parser.parse_args()
    try:
        sample = stream_pilot(
            dataset=args.dataset,
            split=args.split,
            revision=args.revision,
            sample_size=args.sample_size,
            max_scan_records=args.max_scan_records,
            max_source_tokens=args.max_source_tokens,
            min_words=args.min_words,
            max_words=args.max_words,
            seed=args.seed,
            shuffle_buffer=args.shuffle_buffer,
            offset=args.offset,
            max_sentences=args.max_sentences,
            quota_percentages=args.quota_percentages if args.chunks else None,
        )
    except ValueError as error:
        parser.error(str(error))
    records = split_records(sample, args.seed)
    path = write_pilot(
        records,
        args.output_dir,
        dataset=args.dataset,
        revision=args.revision,
        max_scan_records=args.max_scan_records,
        offset=args.offset,
        seed=args.seed,
    )
    print(f"Wrote {len(records)} bounded pilot records to {path}")


if __name__ == "__main__":
    main()

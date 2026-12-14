"""Bounded, streaming-only acquisition and preparation of arXiv abstracts."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from . import DEFAULT_MAX_TOKENS


def _parquet_shards(dataset: str, split: str, revision: str | None) -> list[str]:
    from datasets import load_dataset_builder
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RevisionNotFoundError

    builder = load_dataset_builder(dataset, revision=revision)
    files = (builder.config.data_files or {}).get(split, [])
    if not files:
        raise ValueError(f"Dataset {dataset!r} has no files for split {split!r}")
    if all(path.endswith(".parquet") for path in files):
        return list(files)

    if revision not in (None, "main"):
        raise ValueError("Backward scans of non-Parquet revisions require --revision main")
    api = HfApi()
    try:
        export_revision = api.dataset_info(dataset, revision="refs/convert/parquet").sha
    except RevisionNotFoundError as error:
        raise ValueError(f"No Parquet export is available for {dataset!r}") from error
    export_split = f"{builder.config.name}/{split}/"
    paths = sorted(
        path
        for path in api.list_repo_files(dataset, repo_type="dataset", revision=export_revision)
        if path.startswith(export_split) and path.endswith(".parquet")
    )
    if not paths:
        raise ValueError(f"No complete Parquet export is available for {dataset!r} split {split!r}")
    return [f"hf://datasets/{dataset}@{export_revision}/{path}" for path in paths]


def _backward_rows(
    shards: Sequence[str], offset: int, limit: int
) -> Iterator[dict[str, Any]]:
    """Skip rows from the tail using Parquet metadata and read only intersecting groups."""
    from pyarrow.parquet import ParquetFile

    for shard in reversed(shards):
        with ParquetFile(shard) as parquet:
            if offset >= parquet.metadata.num_rows:
                offset -= parquet.metadata.num_rows
                continue
            for group in reversed(range(parquet.num_row_groups)):
                row_count = parquet.metadata.row_group(group).num_rows
                if offset >= row_count:
                    offset -= row_count
                    continue
                end = row_count - offset
                count = min(limit, end)
                rows = parquet.read_row_group(group).slice(end - count, count).to_pylist()
                yield from reversed(rows)
                limit -= count
                if not limit:
                    return
                offset = 0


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


def stream_sample(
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
    direction: str | None = None,
    max_sentences: int = 8,
    quota_percentages: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    """Return a bounded sample from a bounded scan of a streamed dataset."""
    if offset < 0:
        raise ValueError("--offset must be non-negative")
    if direction not in (None, "forward", "back"):
        raise ValueError("--direction must be forward or back")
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

    if direction == "back":
        window = _backward_rows(_parquet_shards(dataset, split, revision), offset, max_scan_records)
    else:
        from datasets import load_dataset

        stream = load_dataset(dataset, split=split, revision=revision, streaming=True)
        if direction is None and hasattr(stream, "shuffle"):
            stream = stream.shuffle(seed=seed, buffer_size=shuffle_buffer)
        window = itertools.islice(stream, offset, offset + max_scan_records)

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
        raise ValueError(f"No eligible records found after offset {offset} within the scan limit")
    print(
        f"Stream complete: scanned {scanned} records; "
        f"selected {len(selected)} records",
        flush=True,
    )
    return selected


def split_records(
    records: list[dict[str, Any]], seed: int, *, preserve_order: bool = False
) -> list[dict[str, Any]]:
    """Assign deterministic splits without duplicating source records."""
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    for index, record in enumerate(shuffled):
        fraction = index / n
        record["split"] = "train" if fraction < 0.8 else "validation" if fraction < 0.9 else "test"
    return list(records) if preserve_order else shuffled


def write_sample(records: Iterable[dict[str, Any]], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream and sample arXiv abstracts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("output", type=Path, help="Path to the output JSONL file")
    parser.add_argument("--dataset", default="common-pile/arxiv_abstracts", help="Dataset name")
    parser.add_argument("--split", default="train", help="Upstream dataset split to stream")
    parser.add_argument("--revision", default="main", help="Upstream dataset revision")
    parser.add_argument(
        "--direction",
        choices=("forward", "back"),
        default=argparse.SUPPRESS,
        help="Scan from the beginning or end in dataset order. Omit to use shuffled sampling.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=argparse.SUPPRESS,
        help="Skip this many records from the starting end (0 with --direction, 200000 otherwise).",
    )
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
    if args.output.is_dir():
        parser.error("output must be a file path")
    direction = getattr(args, "direction", None)
    offset = getattr(args, "offset", 0 if direction else 200_000)
    try:
        sample = stream_sample(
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
            offset=offset,
            direction=direction,
            max_sentences=args.max_sentences,
            quota_percentages=args.quota_percentages if args.chunks else None,
        )
    except ValueError as error:
        parser.error(str(error))
    records = split_records(sample, args.seed, preserve_order=direction is not None)
    path = write_sample(records, args.output)
    print(f"Wrote {len(records)} records to {path}")


if __name__ == "__main__":
    main()

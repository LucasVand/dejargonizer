"""Check fetch-data JSONL files for shared records and papers."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

CHUNK_SUFFIX = re.compile(r":(?:full|s[0-9]+-[0-9]+)$")


@dataclass
class DatasetIDs:
    path: Path
    rows: int = 0
    records: set[str] = field(default_factory=set)
    papers: set[str] = field(default_factory=set)


def read_ids(path: Path) -> DatasetIDs:
    dataset = DatasetIDs(path)
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            record_id = row.get("id")
            if not isinstance(record_id, str) or not record_id.strip():
                raise ValueError(f"{path}:{line_number}: expected a nonempty id string")

            metadata = row.get("metadata")
            parent_id = metadata.get("parent_id") if isinstance(metadata, dict) else None
            if parent_id is None:
                parent_id = CHUNK_SUFFIX.sub("", record_id)
            if not isinstance(parent_id, str) or not parent_id.strip():
                raise ValueError(f"{path}:{line_number}: expected a nonempty paper ID")

            dataset.rows += 1
            dataset.records.add(record_id)
            dataset.papers.add(parent_id)
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare fetch-data JSONL files for overlap.")
    parser.add_argument("files", nargs="+", type=Path, metavar="JSONL", help="Files to compare")
    parser.add_argument("--show-ids", action="store_true", help="List the shared IDs for each pair")
    args = parser.parse_args()
    if len(args.files) < 2:
        parser.error("pass at least two JSONL files")
    try:
        datasets = [read_ids(path) for path in args.files]
    except (ValueError, OSError) as error:
        parser.error(str(error))

    for dataset in datasets:
        print(
            f"{dataset.path}  {dataset.rows:,} rows, "
            f"{len(dataset.records):,} unique records, {len(dataset.papers):,} unique papers"
        )
    for first, second in combinations(datasets, 2):
        print(f"\n{first.path} vs {second.path}")
        for label, shared in (
            ("record", first.records & second.records),
            ("paper", first.papers & second.papers),
        ):
            print(f"  {len(shared):,} shared {label} IDs")
            if args.show_ids:
                for shared_id in sorted(shared):
                    print(f"    {shared_id}")


if __name__ == "__main__":
    main()

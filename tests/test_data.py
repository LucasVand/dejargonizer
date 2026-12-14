import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dejargonizer.fetch_data import _backward_rows, _quota_targets, main, split_records, stream_sample


def test_split_records_is_deterministic_and_complete():
    records = [{"id": str(i), "source": f"source {i}"} for i in range(10)]
    first = split_records(records, seed=42)
    second = split_records(records, seed=42)
    assert first == second
    assert {record["id"] for record in first} == {str(i) for i in range(10)}


def test_stream_sample_uses_streaming_and_stops_at_sample(monkeypatch):
    calls = []

    class FakeStream:
        def __iter__(self):
            for index in range(10):
                yield {"id": str(index), "abstract": "word " * 50}

        def shuffle(self, **kwargs):
            return self

    def fake_load_dataset(*args, **kwargs):
        calls.append(kwargs)
        return FakeStream()

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)
    records = stream_sample(
        dataset="test",
        split="train",
        revision="main",
        sample_size=2,
        max_scan_records=5,
        max_source_tokens=100,
        min_words=2,
        max_words=100,
        seed=1,
        shuffle_buffer=2,
    )
    assert len(records) == 2
    assert calls[0]["streaming"] is True


def test_chunk_quotas_round_to_requested_sample_size():
    targets = _quota_targets(100, [11.11] * 8 + [11.12])
    assert sum(targets) == 100
    assert max(targets) - min(targets) <= 1


@pytest.mark.parametrize("direction", [None, "forward"])
def test_stream_sample_applies_offset_before_selection(monkeypatch, direction):
    shuffle_calls = []

    class FakeStream:
        def __iter__(self):
            for index in range(10):
                yield {"id": str(index), "abstract": "word " * 50}

        def shuffle(self, **kwargs):
            shuffle_calls.append(kwargs)
            return self

    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: FakeStream())
    records = stream_sample(
        dataset="test",
        split="train",
        revision="main",
        sample_size=2,
        max_scan_records=2,
        offset=4,
        direction=direction,
        max_source_tokens=100,
        min_words=2,
        max_words=100,
        seed=1,
        shuffle_buffer=2,
    )
    assert [record["id"] for record in records] == ["4", "5"]
    assert bool(shuffle_calls) == (direction is None)


@pytest.fixture
def parquet_shards(tmp_path):
    shards = []
    for start in range(0, 12, 4):
        path = tmp_path / f"{start}.parquet"
        table = pa.table(
            {"id": [str(index) for index in range(start, start + 4)], "abstract": ["content"] * 4}
        )
        pq.write_table(table, path, row_group_size=2)
        shards.append(str(path))
    return shards


def test_backward_offset_crosses_shards_and_row_groups(parquet_shards):
    rows = _backward_rows(parquet_shards, offset=5, limit=4)
    assert [row["id"] for row in rows] == ["6", "5", "4", "3"]


@pytest.mark.parametrize(
    ("offset_args", "expected_ids"),
    [([], ["11", "10", "9"]), (["--offset", "3"], ["8", "7", "6"])],
)
def test_fetch_data_back_writes_records_in_scan_order(
    monkeypatch, tmp_path, parquet_shards, offset_args, expected_ids
):
    output = tmp_path / "nested" / "abstracts.jsonl"
    monkeypatch.setattr("dejargonizer.fetch_data._parquet_shards", lambda *_: parquet_shards)
    monkeypatch.setattr(
        "sys.argv",
        [
            "fetch-data", str(output), "--direction", "back", *offset_args,
            "--min-words", "1", "--no-chunks", "--sample-size", "3", "--max-scan-records", "3",
        ],
    )
    main()

    ids = [json.loads(line)["id"] for line in output.read_text().splitlines()]
    assert ids == expected_ids
    assert list(output.parent.iterdir()) == [output]

import asyncio
import hashlib
import json
from collections import Counter

import httpx
import pytest

from dejargonizer.labeling import SYSTEM_PROMPTS, _performance_message, label_records, main


def test_split_filter_only_labels_requested_records(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "labels.jsonl"
    source.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": split,
                    "split": split,
                    "source": f"Source text for {split}.",
                }
            )
            for split in ("train", "validation")
        )
        + "\n"
    )
    async def simplify(source, **kwargs):
        return f"Simple {source}"

    monkeypatch.setattr("dejargonizer.labeling._ollama_target", simplify)
    label_records(
        source,
        output,
        model="test",
        split_filter="validation",
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["split"] for row in rows] == ["validation"]
    assert rows[0]["prompt_version"] == "v2"


@pytest.mark.parametrize(
    ("prompt_args", "expected_version"),
    [
        ([], "v2"),
        (["--prompt", "v1"], "v1"),
        (["--prompt-version", "v1"], "v1"),
        (["--prompt", "v3"], "v3"),
    ],
)
def test_prompt_selection_controls_ollama_request_and_label(
    tmp_path, monkeypatch, prompt_args, expected_version
):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "labels.jsonl"
    source.write_text("".join(
        json.dumps({"id": str(index), "split": "train", "source": f"Technical sentence {index}."}) + "\n"
        for index in range(3)
    ))
    endpoints_seen = Counter()

    def respond(request):
        assert request.url.path == "/api/chat"
        endpoints_seen[request.url.host] += 1
        payload = json.loads(request.content)
        assert payload["options"]["num_predict"] == 512
        assert payload["messages"][0] == {
            "role": "system", "content": SYSTEM_PROMPTS[expected_version]
        }
        return httpx.Response(200, json={"message": {"content": "A simple explanation."}})

    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: async_client(
            transport=httpx.MockTransport(respond), **kwargs
        ),
    )
    monkeypatch.setattr(
        "sys.argv", [
            "generate-pairs", "--input", str(source), "--output", str(output),
            "--endpoints", "http://first.test", "http://second.test", *prompt_args,
        ],
    )
    main()

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 3
    assert all(row["target"] == "A simple explanation." for row in rows)
    assert {row["prompt_version"] for row in rows} == {expected_version}
    assert set(endpoints_seen) == {"first.test", "second.test"}


def test_resume_warns_when_output_contains_a_different_prompt(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "labels.jsonl"
    first = {"id": "first", "split": "train", "source": "The first example."}
    second = {"id": "second", "split": "train", "source": "The second example."}
    source.write_text("".join(json.dumps(row) + "\n" for row in (first, second)))
    output.write_text(json.dumps({
        **first,
        "target": "An existing rewrite.",
        "source_hash": hashlib.sha256(first["source"].encode()).hexdigest(),
        "prompt_version": "v2",
    }) + "\n")

    async def simplify(text, *, prompt_version, **kwargs):
        assert text == second["source"]
        assert prompt_version == "v1"
        return "A new rewrite."

    monkeypatch.setattr("dejargonizer.labeling._ollama_target", simplify)
    label_records(source, output, model="test", prompt_version="v1")

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["prompt_version"] for row in rows] == ["v2", "v1"]
    assert "already contains labels from v2 (1)" in capsys.readouterr().err


def test_performance_message_reports_rate_and_eta():
    message = _performance_message(processed=25, pending=100, elapsed=50)
    assert "0.50 queries/s" in message
    assert "elapsed 0h 00m 50s" in message
    assert "ETA 0h 02m 30s" in message


@pytest.mark.parametrize(
    ("elapsed", "duration"),
    [(3665, "1h 01m 05s"), (86400, "1d 00h 00m 00s"), (183845, "2d 03h 04m 05s")],
)
def test_performance_message_uses_same_format_for_elapsed_and_eta(elapsed, duration):
    message = _performance_message(processed=1, pending=2, elapsed=elapsed)
    assert f"elapsed {duration}; ETA {duration}" in message


def test_performance_message_reports_unknown_eta_before_first_result():
    message = _performance_message(processed=0, pending=100, elapsed=1)
    assert "ETA unknown" in message


def test_performance_message_includes_existing_records():
    message = _performance_message(
        processed=8,
        pending=16351,
        elapsed=4,
        existing=3649,
        total=20000,
    )
    assert "Progress: 3657/20000 records" in message
    assert "8/16351 new requests" in message


def test_labeling_ignores_malformed_existing_output(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "labels.jsonl"
    source.write_text(
        json.dumps(
            {
                "id": "validation",
                "split": "validation",
                "source": "Source text for validation.",
            }
        )
        + "\n"
    )
    output.write_bytes(b'\nnot valid json\n{"target":"\xc3')
    async def simplify(source, **kwargs):
        return f"Simple {source}"

    monkeypatch.setattr("dejargonizer.labeling._ollama_target", simplify)
    label_records(
        source,
        output,
        model="test",
    )
    rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    assert rows[-1]["target"] == "Simple Source text for validation."


def test_multiple_endpoints_take_work_as_they_finish(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "labels.jsonl"
    source.write_text("".join(
        json.dumps({"id": str(index), "split": "train", "source": text}) + "\n"
        for index, text in enumerate(("slow record", "fast record", "third record", "fast record"))
    ))
    slow_endpoint = "http://localhost:11434"
    fast_endpoint = "http://localhost:11435"
    fast_received_more_work = asyncio.Event()
    requests = Counter()

    async def simplify(source, *, endpoint, **kwargs):
        requests[endpoint] += 1
        if endpoint == slow_endpoint:
            await asyncio.wait_for(fast_received_more_work.wait(), timeout=5)
            assert requests[endpoint] == 1
        elif requests[endpoint] == 2:
            fast_received_more_work.set()
        return f"Plain version of {source}."

    monkeypatch.setattr("dejargonizer.labeling._ollama_target", simplify)
    endpoints = [slow_endpoint, fast_endpoint]
    label_records(source, output, model="test", endpoints=endpoints)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert {row["id"] for row in rows} == {"0", "1", "2"}
    assert len(rows) == 3
    assert requests == {slow_endpoint: 1, fast_endpoint: 2}

    label_records(source, output, model="test", endpoints=endpoints)
    assert len(output.read_text().splitlines()) == 3
    assert requests == {slow_endpoint: 1, fast_endpoint: 2}


def test_failed_endpoint_hands_off_to_a_healthy_one(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "labels.jsonl"
    source.write_text("".join(
        json.dumps({"id": str(index), "split": "test", "source": text}) + "\n"
        for index, text in enumerate(("First abstract.", "Second abstract."))
    ))
    bad_endpoint = "http://localhost:11434"
    good_endpoint = "http://localhost:11435"
    requests = Counter()

    async def simplify(source, *, endpoint, **kwargs):
        requests[endpoint] += 1
        if endpoint == bad_endpoint:
            raise httpx.ConnectError("connection refused")
        return f"This is a plain version of {source}"

    monkeypatch.setattr("dejargonizer.labeling._ollama_target", simplify)
    label_records(source, output, model="test", endpoints=[bad_endpoint, good_endpoint])
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert {row["id"] for row in rows} == {"0", "1"}
    assert all(row["issues"] == [] for row in rows)
    assert requests == {bad_endpoint: 1, good_endpoint: 2}


def test_saved_labels_survive_an_endpoint_outage(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "labels.jsonl"
    source.write_text("".join(
        json.dumps({"id": str(index), "split": "train", "source": text}) + "\n"
        for index, text in enumerate(("First abstract.", "Second abstract."))
    ))
    calls = Counter()

    async def simplify(source, **kwargs):
        calls[source] += 1
        if source == "Second abstract." and calls[source] == 1:
            raise httpx.ReadTimeout("endpoint stalled")
        return f"Plain version of {source}"

    monkeypatch.setattr("dejargonizer.labeling._ollama_target", simplify)
    with pytest.raises(RuntimeError, match=r"outstanding records \(1\)"):
        label_records(source, output, model="test")
    assert json.loads(output.read_text())["id"] == "0"

    label_records(source, output, model="test")
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["id"] for row in rows] == ["0", "1"]
    assert calls == {"First abstract.": 1, "Second abstract.": 2}

import asyncio
import hashlib
import json
import time
from collections import Counter

import httpx
import pytest

from dejargonizer.labeling import (
    SYSTEM_PROMPTS,
    _EndpointState,
    _performance_message,
    label_records,
    main,
)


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
    assert "8/16351 new records" in message
    assert "[####--------------------] 18.3%" in message


def test_endpoint_progress_shows_remaining_retry_time():
    state = _EndpointState("http://localhost:11434", retry_at=250)
    assert "waiting  retry in 0h 04m 00s" in state.progress_line(now=10, elapsed=1)
    assert "waiting  retry in 0h 00m 05s" in state.progress_line(now=245.5, elapsed=236.5)
    assert "idle  retry in --" in state.progress_line(now=250, elapsed=241)
    state.busy = True
    assert "busy  retry in --" in state.progress_line(now=251, elapsed=242)


def test_live_log_emits_independent_terminal_frames(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "labels.jsonl"
    source.write_text("".join(
        json.dumps({"id": str(i), "split": "train", "source": f"Technical text {i}."}) + "\n"
        for i in range(4)
    ))

    async def simplify(source, **kwargs):
        return "Plain text."

    monkeypatch.setattr("dejargonizer.labeling._ollama_target", simplify)
    monkeypatch.setattr("sys.argv", [
        "generate-pairs", "--input", str(source), "--output", str(output), "--live-log",
        "--endpoints", *(f"http://localhost:{port}" for port in range(11434, 11438)),
    ])
    main()

    log = capsys.readouterr().out
    assert "\x1b[2J" not in log
    _, first, final = log.rstrip("\n").split("\n")
    assert first.count("\x1b[2K") == final.count("\x1b[2K") == 6
    assert first.endswith("\x1b[5F\x1bM\x1b[?7h")
    assert "\x1bM" not in final
    assert "Progress: 0/4 records" in first
    assert "http://localhost:11434  busy" in first
    assert "Progress: 4/4 records" in final
    assert "1 succeeded  0 failed" in final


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


@pytest.mark.parametrize(
    ("response_kwargs", "expected_error"),
    [
        (None, "connection refused"),
        (
            {"json": {"error": "runner exited\nwhile generating"}},
            "HTTP 500: runner exited while generating",
        ),
        ({"text": "Internal Server Error"}, "500 Internal Server Error"),
    ],
)
def test_failed_endpoint_hands_off_to_a_healthy_one(
    tmp_path, monkeypatch, capsys, response_kwargs, expected_error,
):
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
            if response_kwargs is None:
                raise httpx.ConnectError("connection refused")
            response = httpx.Response(
                500, request=httpx.Request("POST", f"{endpoint}/api/chat"), **response_kwargs,
            )
            response.raise_for_status()
        return f"This is a plain version of {source}"

    monkeypatch.setattr("dejargonizer.labeling._ollama_target", simplify)
    label_records(source, output, model="test", endpoints=[bad_endpoint, good_endpoint])
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert {row["id"] for row in rows} == {"0", "1"}
    assert all(row["issues"] == [] for row in rows)
    assert requests == {bad_endpoint: 1, good_endpoint: 2}
    assert expected_error in capsys.readouterr().err


def test_retry_delay_grows_quadratically_and_resets_after_success(tmp_path, monkeypatch, capsys):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "labels.jsonl"
    source.write_text("".join(
        json.dumps({"id": str(index), "split": "train", "source": text}) + "\n"
        for index, text in enumerate(("First abstract.", "Second abstract."))
    ))
    attempts = []

    async def simplify(source, **kwargs):
        attempts.append(time.monotonic())
        if len(attempts) in (1, 2, 3, 5):
            raise httpx.ReadTimeout("endpoint stalled")
        return f"Plain version of {source}"

    monkeypatch.setattr("dejargonizer.labeling._ollama_target", simplify)
    label_records(source, output, model="test", retry_delay=0.005, max_retry_delay=0.03)
    assert len(attempts) == 6
    for index, delay in [(0, 0.005), (1, 0.02), (2, 0.03), (4, 0.005)]:
        assert attempts[index + 1] - attempts[index] >= delay - 0.001
    captured = capsys.readouterr()
    assert captured.err.count("Endpoint retry in 0.005s.") == 2
    assert "Endpoint retry in 0.02s." in captured.err
    assert "Endpoint retry in 0.03s." in captured.err
    assert "http://localhost:11434  busy" in captured.out
    assert "2 succeeded  4 failed" in captured.out
    assert "Progress: 2/2 records [########################] 100.0%" in captured.out
    assert "\x1b" not in captured.out

    label_records(source, output, model="test")
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert sorted(row["id"] for row in rows) == ["0", "1"]
    assert len(attempts) == 6


def test_endpoint_retries_while_another_request_is_still_in_flight(tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    output = tmp_path / "labels.jsonl"
    source.write_text("".join(
        json.dumps({"id": str(index), "split": "train", "source": f"Abstract {index}."}) + "\n"
        for index in range(2)
    ))
    retrying_endpoint = "http://localhost:11434"
    slow_endpoint = "http://localhost:11435"
    recovered = asyncio.Event()
    requests = Counter()

    async def simplify(source, *, endpoint, **kwargs):
        requests[endpoint] += 1
        if endpoint == retrying_endpoint:
            if requests[endpoint] == 1:
                raise httpx.ConnectError("endpoint unavailable")
            recovered.set()
        else:
            await asyncio.wait_for(recovered.wait(), timeout=2)
        return f"Plain version of {source}"

    monkeypatch.setattr("dejargonizer.labeling._ollama_target", simplify)
    label_records(
        source, output, model="test", endpoints=[retrying_endpoint, slow_endpoint], retry_delay=0.005,
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert sorted(row["id"] for row in rows) == ["0", "1"]
    assert requests == {retrying_endpoint: 2, slow_endpoint: 1}

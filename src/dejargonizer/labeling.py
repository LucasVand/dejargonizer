"""Generate auditable silver labels with Ollama."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import shutil
import sys
import textwrap
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TextIO

import httpx

from . import DEFAULT_MAX_TOKENS
from .quality import clean_target, validate_target

DEFAULT_ENDPOINT = "http://localhost:11434"
DEFAULT_PROMPT_VERSION = "v2"
DEFAULT_RETRY_DELAY = 2.0
DEFAULT_MAX_RETRY_DELAY = 240.0
DEFAULT_PROGRESS_INTERVAL = 1.0

SYSTEM_PROMPTS = {
    "v1": """Rewrite the technical English aggressively for a general audience with no
specialist background. Prefer familiar everyday words over technical vocabulary. Replace jargon
with plain explanations whenever possible, and briefly explain technical terms that must remain.
Break long or complicated sentences into short, direct sentences. Make the result substantially
easier to read while preserving the complete original meaning, facts, numbers, units, names,
uncertainty, comparisons, and limitations. Do not weaken, strengthen, or invent claims. Do not
summarize away important details.

Your response must contain ONLY the rewritten plain-English text. Do not include an introduction,
preface, explanation, heading, label, quotation marks, Markdown, code fences, or any statement
such as "Here is the simplified version." Say nothing before or after the rewrite.""",
    "v2": """Rewrite the input for an adult with no background in the subject.

Replace difficult words and phrases with familiar words or short explanations. Use a few simple
words when a single word would lose precision. When a technical term is essential, explain it
in plain English the first time it appears.

“We assume the material is isotropic.” → “We assume the material has the same properties in every direction.”
“The treatment may mitigate the effect.” → “The treatment may reduce the effect.”

Preserve every claim, comparison, condition, and limitation. Keep uncertainty words such as
“may” and “suggests.” Keep names, numbers, units, and equations accurate.

Use short, direct sentences. Before answering, check that the main ideas are still present and
that any remaining jargon is explained.

Output only the rewritten passage as plain text. Begin with its first sentence and stop after
its last sentence. Omit prefaces, headings, labels, notes, and comments about your edits,
including “Here's the rewritten text” and “Note: I've kept the main ideas and technical terms.”""",
    "v3": """Rewrite the source passage in plain English for an adult new to the subject.

Replace difficult words with familiar words or short phrases. Keep a technical term when it
identifies something specific, and explain it in plain words on first use. Give each main idea
its own short, direct sentence. Aim for roughly the source length and use extra words where
needed to explain a term or preserve a detail.

Keep each claim, condition, and limitation. Preserve which things are being compared and which
is higher, lower, earlier, or later. Keep the distinction between what was measured, predicted,
or proposed, and preserve the source's level of certainty.

Copy reported values, signs, units, ranges, inequalities, and uncertainties as written. Keep
each quantity attached to what it measures. Preserve equations, scientific notation, and
identifiers as written. Simplify the prose around them.

Before answering, silently check the rewrite against the source for missing details, changed
numbers, reversed comparisons, and added claims. Output only the rewritten passage. Start
with its first sentence and stop at its last. Omit headings, prefaces, and notes about editing.""",
}


def _status_message(pending_count: int, total_count: int) -> str:
    if pending_count == 0:
        return f"Labeling complete: {total_count}/{total_count} records already labeled"
    completed_count = total_count - pending_count
    return (
        f"Starting labeling: {completed_count}/{total_count} records already labeled; "
        f"{pending_count} pending"
    )


def _format_duration(total_seconds: float) -> str:
    minutes, seconds = divmod(round(total_seconds), 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    prefix = f"{days}d {hours:02d}h" if days else f"{hours}h"
    return f"{prefix} {minutes:02d}m {seconds:02d}s"


def _performance_message(
    processed: int,
    pending: int,
    elapsed: float,
    *,
    existing: int = 0,
    total: int | None = None,
) -> str:
    rate = processed / elapsed if elapsed > 0 else 0.0
    remaining = max(pending - processed, 0)
    eta = _format_duration(remaining / rate) if rate > 0 else "unknown"
    total = existing + pending if total is None else total
    completed = min(existing + processed, total)
    fraction = completed / total if total else 1.0
    filled = int(fraction * 24)
    bar = "#" * filled + "-" * (24 - filled)
    return (
        f"Progress: {completed}/{total} records [{bar}] {fraction:.1%}\n"
        f"{processed}/{pending} new records; "
        f"{rate:.2f} queries/s; elapsed {_format_duration(elapsed)}; ETA {eta}"
    )


@dataclass
class _EndpointState:
    url: str
    busy: bool = False
    successes: int = 0
    failures: int = 0
    consecutive_failures: int = 0
    retry_at: float = 0.0

    def progress_line(self, now: float, elapsed: float) -> str:
        retry_in = "--"
        if self.busy:
            status = "busy"
        elif self.retry_at > now:
            status = "waiting"
            retry_in = _format_duration(math.ceil(self.retry_at - now))
        else:
            status = "idle"
        rate = (self.successes + self.failures) / elapsed if elapsed else 0.0
        return (
            f"  {self.url}  {status}  retry in {retry_in}  {rate:.2f} queries/s  "
            f"{self.successes:,} succeeded  {self.failures:,} failed"
        )


class _ProgressDisplay:
    def __init__(self, stream: TextIO, interval: float, *, live_log: bool) -> None:
        self.stream = stream
        self.interactive = stream.isatty() and os.environ.get("TERM") != "dumb"
        self.interval = interval
        self.live_log = live_log
        self._lines = 0

    def _clear(self) -> None:
        if self._lines:
            self.stream.write(f"\x1b[{self._lines}F\x1b[J")
            self._lines = 0

    def update(self, message: str, *, final: bool = False) -> None:
        self._clear()
        if self.interactive:
            size = shutil.get_terminal_size()
            lines = [
                wrapped
                for line in message.splitlines()
                for wrapped in textwrap.wrap(line, width=max(1, size.columns - 1))
            ]
            message = "\n".join(lines)
            if len(lines) < size.lines:
                self._lines = len(lines)
        elif self.live_log:
            lines = message.splitlines()
            # Use one log line per frame so tail can attach between complete frames.
            # Disable terminal wrapping so each status line occupies exactly one row.
            rows = "\x1bE".join(f"\x1b[2K{line}" for line in lines)
            message = f"\r\x1b[?7l{rows}"
            if not final:
                # Rewind one extra row to account for the log's trailing newline.
                message += f"\x1b[{len(lines) - 1}F\x1bM"
            message += "\x1b[?7h"
        print(message, file=self.stream, flush=True)

    def notice(self, message: str) -> None:
        self._clear()
        print(message, file=sys.stderr, flush=True)


def _http_error_detail(error: httpx.HTTPError) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        try:
            body = error.response.json()
        except ValueError:
            body = None
        message = body.get("error") if isinstance(body, dict) else None
        if isinstance(message, str) and message.strip():
            message = " ".join(message.split())
            return f"HTTP {error.response.status_code}: {message}"
    return str(error)


async def _ollama_target(
    source: str,
    *,
    client: httpx.AsyncClient,
    endpoint: str,
    model: str,
    prompt_version: str,
    temperature: float,
    max_tokens: int,
) -> str:
    response = await client.post(
        f"{endpoint}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPTS[prompt_version]},
                {"role": "user", "content": source},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        },
    )
    response.raise_for_status()
    payload = response.json()
    message = payload.get("message") if isinstance(payload, dict) else None
    target = message.get("content") if isinstance(message, dict) else None
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Ollama returned no label text")
    return target.strip()


def _read_completed_labels(output: Path) -> tuple[set[str], Counter[str]]:
    completed: set[str] = set()
    prompt_versions: Counter[str] = Counter()
    if not output.exists():
        return completed, prompt_versions

    valid_lines = []
    needs_repair = False
    with output.open("rb") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                needs_repair = True
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict) or not isinstance(item.get("source_hash"), str):
                    raise ValueError("expected an object with a source hash")
            except ValueError as error:
                needs_repair = True
                print(f"Warning: ignoring labeled-output line {line_number}: {error}", file=sys.stderr)
                continue
            completed.add(item["source_hash"])
            prompt_version = item.get("prompt_version")
            if isinstance(prompt_version, str) and prompt_version:
                prompt_versions[prompt_version] += 1
            valid_lines.append(line.rstrip(b"\r\n") + b"\n")
            needs_repair |= not line.endswith(b"\n")

    if needs_repair:
        repaired = NamedTemporaryFile(mode="wb", dir=output.parent, delete=False)
        temporary_path = Path(repaired.name)
        try:
            with repaired:
                repaired.writelines(valid_lines)
            temporary_path.replace(output)
        finally:
            temporary_path.unlink(missing_ok=True)
    return completed, prompt_versions


async def _write_pending_labels(
    pending: deque[tuple[str, dict[str, Any]]],
    output: TextIO,
    *,
    endpoints: list[str],
    model: str,
    prompt_version: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    retry_delay: float,
    max_retry_delay: float,
    progress_interval: float,
    live_log: bool,
    existing: int,
) -> None:
    started_at = time.monotonic()
    total_pending = len(pending)
    processed = 0
    states = [_EndpointState(endpoint) for endpoint in endpoints]
    in_flight: dict[asyncio.Task[str], tuple[_EndpointState, str, dict[str, Any]]] = {}
    display = _ProgressDisplay(sys.stdout, progress_interval, live_log=live_log)
    next_update = started_at

    def show_progress(now: float, *, final: bool = False) -> None:
        elapsed = now - started_at
        summary = _performance_message(processed, total_pending, elapsed, existing=existing)
        message = "\n".join([summary, *(state.progress_line(now, elapsed) for state in states)])
        display.update(message, final=final)

    limits = httpx.Limits(max_connections=len(endpoints), max_keepalive_connections=len(endpoints))
    async with httpx.AsyncClient(timeout=timeout, limits=limits, trust_env=False) as client:
        try:
            while pending or in_flight:
                now = time.monotonic()
                for state in states:
                    if not pending:
                        break
                    if state.busy or state.retry_at > now:
                        continue
                    source_hash, record = pending.popleft()
                    task = asyncio.create_task(
                        _ollama_target(
                            record["source"],
                            client=client,
                            endpoint=state.url,
                            model=model,
                            prompt_version=prompt_version,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    )
                    state.busy = True
                    in_flight[task] = (state, source_hash, record)

                if now >= next_update:
                    show_progress(now)
                    next_update = now + display.interval
                wake_at = next_update
                if pending:
                    for state in states:
                        if not state.busy and state.retry_at > now:
                            wake_at = min(wake_at, state.retry_at)
                wait = max(0.0, wake_at - time.monotonic())
                if not in_flight:
                    await asyncio.sleep(wait)
                    continue
                done, _ = await asyncio.wait(
                    in_flight, timeout=wait, return_when=asyncio.FIRST_COMPLETED,
                )
                for task in done:
                    state, source_hash, record = in_flight.pop(task)
                    state.busy = False
                    item = {
                        "id": record["id"],
                        "split": record["split"],
                        "source": record["source"],
                        "source_hash": source_hash,
                        "label_provider": "ollama",
                        "label_model": model,
                        "prompt_version": prompt_version,
                    }
                    try:
                        target = clean_target(task.result())
                        item.update(target=target, issues=validate_target(record["source"], target))
                    except httpx.HTTPError as error:
                        pending.append((source_hash, record))
                        state.failures += 1
                        state.consecutive_failures += 1
                        delay = min(max_retry_delay, retry_delay * state.consecutive_failures**2)
                        state.retry_at = time.monotonic() + delay
                        display.notice(
                            f"Warning: {state.url} failed for {record['id']} ({_http_error_detail(error)}). "
                            f"Record requeued. Endpoint retry in {delay:g}s."
                        )
                        next_update = 0.0
                        continue
                    except ValueError as error:
                        state.failures += 1
                        item.update(target="", issues=["labeling_error"], error=str(error))
                        display.notice(f"ERROR for {record['id']} from {state.url}: {error}")
                        if display.interactive:
                            next_update = 0.0
                    else:
                        state.successes += 1
                        state.consecutive_failures = 0
                        state.retry_at = 0.0

                    output.write(json.dumps(item, ensure_ascii=False) + "\n")
                    output.flush()
                    processed += 1
        finally:
            for task in in_flight:
                task.cancel()
            await asyncio.gather(*in_flight, return_exceptions=True)
            for state in states:
                state.busy = False
                state.retry_at = 0.0
            show_progress(time.monotonic(), final=True)


def label_records(
    input_path: str | Path,
    output_path: str | Path,
    *,
    model: str,
    endpoints: list[str] | tuple[str, ...] = (DEFAULT_ENDPOINT,),
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    temperature: float = 0.2,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout: float = 300,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    max_retry_delay: float = DEFAULT_MAX_RETRY_DELAY,
    progress_interval: float = DEFAULT_PROGRESS_INTERVAL,
    live_log: bool = False,
    split_filter: str | None = None,
) -> None:
    if prompt_version not in SYSTEM_PROMPTS:
        choices = ", ".join(SYSTEM_PROMPTS)
        raise ValueError(f"Unknown prompt version {prompt_version!r}. Choose one of {choices}.")
    if not math.isfinite(retry_delay) or retry_delay <= 0:
        raise ValueError("--retry-delay must be a positive finite number of seconds")
    if not math.isfinite(max_retry_delay) or max_retry_delay < retry_delay:
        raise ValueError("--max-retry-delay must be finite and at least --retry-delay")
    if not math.isfinite(progress_interval) or progress_interval <= 0:
        raise ValueError("--progress-interval must be a positive finite number of seconds")

    endpoint_urls = []
    for endpoint in endpoints:
        url = httpx.URL(endpoint)
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError(f"Expected an HTTP or HTTPS Ollama endpoint: {endpoint!r}")
        if url.query or url.fragment or url.userinfo:
            raise ValueError(
                "Ollama endpoints must be base URLs without credentials, queries, or fragments"
            )
        normalized = str(url).rstrip("/")
        if normalized not in endpoint_urls:
            endpoint_urls.append(normalized)
    if not endpoint_urls:
        raise ValueError("Provide at least one Ollama endpoint")

    source = Path(input_path)
    output = Path(output_path)
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must use different files")

    records = {}
    with source.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            if split_filter is None or record.get("split") == split_filter:
                source_hash = hashlib.sha256(record["source"].encode()).hexdigest()
                records.setdefault(source_hash, record)

    completed, existing_prompts = _read_completed_labels(output)
    pending = deque(
        (source_hash, record) for source_hash, record in records.items() if source_hash not in completed
    )
    existing = len(records) - len(pending)
    other_prompts = [
        f"{version} ({count:,})" for version, count in sorted(existing_prompts.items())
        if version != prompt_version
    ]
    if other_prompts:
        print(
            f"Warning: {output} already contains labels from {', '.join(other_prompts)}. "
            f"New labels will use {prompt_version}. Choose a fresh --output for a single-prompt file.",
            file=sys.stderr,
            flush=True,
        )
    print(_status_message(len(pending), len(records)), flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as file:
        if pending:
            asyncio.run(
                _write_pending_labels(
                    pending,
                    file,
                    endpoints=endpoint_urls,
                    model=model,
                    prompt_version=prompt_version,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    retry_delay=retry_delay,
                    max_retry_delay=max_retry_delay,
                    progress_interval=progress_interval,
                    live_log=live_log,
                    existing=existing,
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate simplified source/target pairs with Ollama.")
    parser.add_argument(
        "--input",
        default="data/interim/pilot.jsonl",
        help="Source JSONL file (default: %(default)s)",
    )
    parser.add_argument(
        "--output",
        default="data/labeled/pilot.jsonl",
        help="Labelled JSONL file (default: %(default)s)",
    )
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--split", choices=("train", "validation", "test"), help="Label one split")
    split.add_argument(
        "--validation", dest="split", action="store_const", const="validation",
        help="Label only validation records",
    )
    split.add_argument(
        "--test", dest="split", action="store_const", const="test",
        help="Label only test records",
    )
    parser.add_argument(
        "--endpoints", "--endpoint",
        nargs="+", action="extend", metavar="URL",
        help=f"Ollama base URLs (default: {DEFAULT_ENDPOINT})",
    )
    parser.add_argument(
        "--model", default="llama3.1:8b", help="Ollama model name (default: %(default)s)"
    )
    parser.add_argument(
        "--prompt", "--prompt-version", dest="prompt_version",
        choices=SYSTEM_PROMPTS,
        default=DEFAULT_PROMPT_VERSION,
        help="Rewrite prompt to send to Ollama (default: %(default)s)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.2, help="Sampling temperature (default: %(default)s)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum target tokens (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout", type=float, default=300, help="Request timeout in seconds (default: %(default)s)"
    )
    parser.add_argument(
        "--retry-delay", type=float, default=DEFAULT_RETRY_DELAY,
        help="Seconds to wait after the first endpoint failure (default: %(default)s)",
    )
    parser.add_argument(
        "--max-retry-delay", type=float, default=DEFAULT_MAX_RETRY_DELAY,
        help="Maximum seconds between endpoint retries (default: %(default)s)",
    )
    parser.add_argument(
        "--progress-interval", type=float, default=DEFAULT_PROGRESS_INTERVAL,
        help="Seconds between progress updates (default: %(default)s)",
    )
    parser.add_argument(
        "--live-log", action="store_true",
        help="Write terminal redraw controls to redirected stdout for viewing with tail -f",
    )
    args = parser.parse_args()

    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be a non-negative finite value")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite value")
    try:
        label_records(
            args.input,
            args.output,
            model=args.model,
            endpoints=args.endpoints or (DEFAULT_ENDPOINT,),
            prompt_version=args.prompt_version,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            retry_delay=args.retry_delay,
            max_retry_delay=args.max_retry_delay,
            progress_interval=args.progress_interval,
            live_log=args.live_log,
            split_filter=args.split,
        )
    except KeyboardInterrupt:
        parser.exit(130, "Labeling interrupted. Rerun to resume from the saved labels.\n")
    except (ValueError, OSError, httpx.InvalidURL, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()

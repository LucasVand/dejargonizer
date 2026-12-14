"""Generate auditable silver labels with Ollama."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import sys
import time
from collections import Counter, deque
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TextIO

import httpx

from . import DEFAULT_MAX_TOKENS
from .quality import clean_target, validate_target

DEFAULT_ENDPOINT = "http://localhost:11434"
DEFAULT_PROMPT_VERSION = "v2"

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
    return (
        f"Progress: {completed}/{total} records; "
        f"{processed}/{pending} new requests; "
        f"{rate:.2f} queries/s; elapsed {_format_duration(elapsed)}; ETA {eta}"
    )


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
    existing: int,
) -> None:
    started_at = time.monotonic()
    total_pending = len(pending)
    processed = 0
    idle = deque(endpoints)
    in_flight: dict[asyncio.Task[str], tuple[str, str, dict[str, Any]]] = {}

    limits = httpx.Limits(max_connections=len(endpoints), max_keepalive_connections=len(endpoints))
    async with httpx.AsyncClient(timeout=timeout, limits=limits, trust_env=False) as client:
        try:
            while pending or in_flight:
                while idle and pending:
                    endpoint = idle.popleft()
                    source_hash, record = pending.popleft()
                    task = asyncio.create_task(
                        _ollama_target(
                            record["source"],
                            client=client,
                            endpoint=endpoint,
                            model=model,
                            prompt_version=prompt_version,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    )
                    in_flight[task] = (endpoint, source_hash, record)

                if not in_flight:
                    raise RuntimeError(
                        f"No Ollama endpoints available. "
                        f"Rerun to process outstanding records ({len(pending)})."
                    )
                done, _ = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    endpoint, source_hash, record = in_flight.pop(task)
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
                        pending.appendleft((source_hash, record))
                        print(
                            f"Warning: {endpoint} failed for {record['id']} ({error}). "
                            "Requeued the record and paused this endpoint for the run.",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue
                    except ValueError as error:
                        item.update(target="", issues=["labeling_error"], error=str(error))
                        print(f"ERROR for {record['id']}: {error}", file=sys.stderr, flush=True)

                    idle.append(endpoint)
                    output.write(json.dumps(item, ensure_ascii=False) + "\n")
                    output.flush()
                    processed += 1
                    print(
                        _performance_message(
                            processed,
                            total_pending,
                            time.monotonic() - started_at,
                            existing=existing,
                        ),
                        flush=True,
                    )
        finally:
            for task in in_flight:
                task.cancel()
            await asyncio.gather(*in_flight, return_exceptions=True)

    elapsed = time.monotonic() - started_at
    print(
        f"Labeling finished: {processed} records in {_format_duration(elapsed)}; "
        f"{processed / elapsed if elapsed else 0.0:.2f} records/s",
        flush=True,
    )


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
    split_filter: str | None = None,
) -> None:
    if prompt_version not in SYSTEM_PROMPTS:
        choices = ", ".join(SYSTEM_PROMPTS)
        raise ValueError(f"Unknown prompt version {prompt_version!r}. Choose one of {choices}.")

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
            print(f"Ollama endpoints: {', '.join(endpoint_urls)}", flush=True)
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
            split_filter=args.split,
        )
    except KeyboardInterrupt:
        parser.exit(130, "Labeling interrupted. Rerun to resume from the saved labels.\n")
    except (ValueError, OSError, httpx.InvalidURL, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()

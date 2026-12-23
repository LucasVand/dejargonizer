"""Shared single-request benchmark statistics and reporting."""

import argparse
import json
import platform
import subprocess
from pathlib import Path
from statistics import fmean

import numpy as np
from tqdm import trange

DEFAULT_TEXT = (
    "The researchers conducted a randomized clinical trial to determine whether "
    "the intervention significantly reduced fatigue among participants."
)


def summarize(samples):
    totals = {key: sum(s[key] for s in samples)
              for key in ("latency_ms", "output_tokens", "decoder_ms", "decoder_steps")}
    p50, p95 = np.percentile([s["latency_ms"] for s in samples], [50, 95])
    return {
        "runs": len(samples),
        "input_tokens": samples[0]["input_tokens"],
        "mean_output_tokens": fmean(s["output_tokens"] for s in samples),
        "limit_hits": sum(s["hit_limit"] for s in samples),
        "mean_latency_ms": totals["latency_ms"] / len(samples),
        "p50_latency_ms": float(p50),
        "p95_latency_ms": float(p95),
        "mean_first_step_ms": fmean(s["first_step_ms"] for s in samples),
        "mean_encoder_ms": fmean(s["encoder_ms"] for s in samples),
        "mean_decoder_ms": totals["decoder_ms"] / len(samples),
        "ms_per_decoder_step": totals["decoder_ms"] / totals["decoder_steps"],
        "output_tokens_per_second": 1000 * totals["output_tokens"] / totals["latency_ms"],
        "requests_per_second": 1000 * len(samples) / totals["latency_ms"],
    }


def measure(mode, runs, warmup, load_ms, request):
    samples = []
    for i in trange(warmup + runs, desc=mode, unit="request"):
        sample = request()
        if i == 0:
            first_ms = sample["latency_ms"]
        if i >= warmup:
            samples.append(sample)
    return {
        "compute_units": mode,
        "load_ms": load_ms, "first_request_ms": first_ms, "warmup": warmup,
        **summarize(samples),
    }


def display(result):
    print("""
{compute_units}   |   {runs} measured requests   |   {warmup} warm-ups
Input tokens             {input_tokens:9d}
Mean output tokens       {mean_output_tokens:9.1f}
Model and tokenizer load {load_ms:9.1f} ms
First request            {first_request_ms:9.1f} ms
Mean latency             {mean_latency_ms:9.1f} ms
Median latency           {p50_latency_ms:9.1f} ms
P95 latency              {p95_latency_ms:9.1f} ms
Mean time to first step  {mean_first_step_ms:9.1f} ms
Mean encoder time        {mean_encoder_ms:9.1f} ms
Mean decoder time        {mean_decoder_ms:9.1f} ms
Time per decoder step    {ms_per_decoder_step:9.2f} ms
End-to-end throughput    {output_tokens_per_second:9.2f} tokens/s
Request throughput       {requests_per_second:9.2f} requests/s
Output limit reached     {limit_hits:9d} times
""".format(**result))


def arguments(description, default_dir):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-dir", type=Path, default=Path(default_dir))
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Repeat this input for each run")
    parser.add_argument("--runs", type=int, default=10, help="Measured requests per mode")
    parser.add_argument("--warmup", type=int, default=2, help="Excluded requests per mode")
    parser.add_argument("--report", type=Path, help="Optional JSON performance report")
    return parser


def run(parser, args, modes, benchmark):
    if args.runs < 1 or args.warmup < 0 or not args.text.strip():
        parser.error("Use positive --runs, nonnegative --warmup and nonempty --text")
    if args.report and args.report.resolve().is_relative_to(args.model_dir.resolve()):
        parser.error("Save the report outside the model directory")
    if platform.system() == "Darwin":
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        system = "macOS " + platform.mac_ver()[0]
    else:
        chip = platform.processor() or platform.machine()
        system = platform.system() + " " + platform.release()
    report = {"chip": chip, "system": system, "results": []}
    print(f"{chip}   |   {system}")
    for mode in modes:
        try:
            result = benchmark(args.model_dir, args.text, args.runs, args.warmup, mode)
        except (RuntimeError, ValueError, OSError) as error:
            print(f"{mode} failed: {error}", flush=True)
            report.setdefault("errors", {})[mode] = str(error)
            continue
        report["results"].append(result)
        display(result)
    if len(report["results"]) > 1:
        print("Compute mode            Median ms    P95 ms    Tokens/s")
        for item in sorted(report["results"], key=lambda r: r["p50_latency_ms"]):
            print(f"{item['compute_units']:<23}{item['p50_latency_ms']:10.1f}"
                  f"{item['p95_latency_ms']:10.1f}{item['output_tokens_per_second']:12.1f}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Saved {args.report}")
    if not report["results"]:
        parser.exit(1, "No benchmark completed successfully.\n")

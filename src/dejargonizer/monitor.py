"""Read-only training dashboard for an SSH terminal."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
from datetime import timedelta
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Footer, Static
from textual_plotext import PlotextPlot

Series = dict[str, list[tuple[int, float]]]

METRICS = {
    "train/loss": "Train", "eval/loss": "Validation",
    "train/learning_rate": "LR", "train/grad_norm": "Grad norm",
    "eval/sari": "SARI", "eval/source_similarity": "Similarity",
    "eval/copy_rate": "Copy", "eval/readability_gain": "Readability gain",
    "eval/number_preservation": "Numbers", "eval/empty_rate": "Empty",
}


def checkpoint_data(output: Path) -> tuple[str, Series]:
    paths = sorted(output.glob("checkpoint-*/trainer_state.json"),
                   key=lambda p: p.parent.stat().st_mtime, reverse=True)
    for path in paths:
        try:
            state = json.loads(path.read_text())
        except (OSError, ValueError):
            continue  # A save or checkpoint rotation may be in progress.
        data: Series = {}
        for row in state.get("log_history", []):
            for key, value in row.items():
                tag = key.replace("eval_", "eval/", 1) if key.startswith("eval_") else "train/" + key
                if tag in METRICS or tag == "train/epoch":
                    data.setdefault(tag, []).append((row["step"], value))
        if state.get("max_steps"):
            data["train/max_steps"] = [(state["global_step"], state["max_steps"])]
        return f"{path.parent.name} (checkpoint only)", data
    return f"Waiting for logs in {output}", {}


class LogReader:
    def __init__(self, output: Path):
        self.output = output
        self.run = None
        self.events = None

    def read(self) -> tuple[str, Series]:
        newest = max((self.output / "runs").rglob("events.out.tfevents.*"),
                     key=lambda p: p.stat().st_mtime_ns, default=None)
        if newest is None:
            return checkpoint_data(self.output)
        if newest.parent != self.run:
            self.events = EventAccumulator(str(newest.parent), size_guidance={"scalars": 0})
            self.run = newest.parent
        events = self.events.Reload()
        data = {}
        for tag in events.Tags()["scalars"]:
            points = events.Scalars(tag)
            data[tag] = [(p.step, p.value) for p in points if math.isfinite(p.value)]
            if tag == "train/loss" and len(points) > 1:
                first, last = points[max(0, len(points) - 11)], points[-1]
                elapsed = last.wall_time - first.wall_time
                if elapsed > 0 and last.step > first.step:
                    data["speed"] = [(last.step, (last.step - first.step) / elapsed)]
        return self.run.name, data


def summary(data: Series) -> str:
    def latest(tag):
        return data[tag][-1][1]

    step = max((points[-1][0] for points in data.values() if points), default=0)
    total = int(latest("train/max_steps")) if data.get("train/max_steps") else 0
    line = f"Step {step:,}"
    if total:
        line += f" / {total:,} ({step / total:.1%})"
    if data.get("train/epoch"):
        line += f"   Epoch {latest('train/epoch'):.2f}"
    if data.get("train/train_runtime"):
        line += "   Finished"
    elif data.get("speed"):
        speed = latest("speed")
        line += f"   {speed:.3g} steps/s"
        if total > step:
            line += f"   ETA {timedelta(seconds=round((total - step) / speed))}"
    fields = []
    for tag, label in METRICS.items():
        if data.get(tag):
            fmt = ".1%" if tag in {"eval/copy_rate", "eval/empty_rate", "eval/number_preservation"} else ".5g"
            fields.append(f"{label} {latest(tag):{fmt}}")
            if tag == "eval/loss":
                fields.append(f"Best {min(v for _, v in data[tag]):.5g}")
    return line + "\n" + ("   ".join(fields) or "Waiting for the first logged step…")


def gpu_status() -> str:
    try:
        result = subprocess.run([
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ], capture_output=True, text=True, check=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return "GPU stats unavailable (nvidia-smi)"
    lines = []
    for row in result.stdout.splitlines():
        values = [v.strip() for v in row.split(",")]
        if len(values) == 5:
            index, load, used, total, temp = values
            lines.append(f"GPU {index}   {load:>3}%   {used:>5} / {total} MiB   {temp}°C")
    return "\n".join(lines) or "No NVIDIA GPUs detected"


class Monitor(App):
    BINDINGS = [("q", "quit", "Quit"), ("r", "reload", "Refresh"), ("g", "gpu", "GPU")]
    CSS = """
    #source { color: $accent; text-style: bold; }
    #stats { padding: 0 1; }
    #gpu { color: $success; padding: 0 1; }
    PlotextPlot { width: 100%; height: 1fr; min-height: 10; }
    """

    def __init__(self, output: Path):
        super().__init__()
        self.reader = LogReader(output)
        self.show_gpu = True
        self.busy = False

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Static(markup=False, id="source")
            yield Static(markup=False, id="stats")
            yield PlotextPlot()
            yield Static(markup=False, id="gpu")
        yield Footer()

    def on_mount(self):
        self.set_interval(5, self.action_reload)
        self.run_worker(self.action_reload())

    def action_gpu(self):
        self.show_gpu = not self.show_gpu
        self.query_one("#gpu").display = self.show_gpu
        self.run_worker(self.action_reload())

    async def action_reload(self):
        if self.busy:
            return
        self.busy = True
        try:
            source, data = await asyncio.to_thread(self.reader.read)
            gpu = await asyncio.to_thread(gpu_status) if self.show_gpu else ""
            self.draw_data(source, data, gpu)
        except (OSError, ValueError) as error:
            self.query_one("#source", Static).update(f"Retrying: {error}")
        finally:
            self.busy = False

    def draw_data(self, source: str, data: Series, gpu: str):
        self.query_one("#source", Static).update(f"Dejargonizer   /   {source}")
        self.query_one("#stats", Static).update(summary(data))
        self.query_one("#gpu", Static).update(gpu)
        graph = self.query_one(PlotextPlot)
        plot = graph.plt
        plot.clear_data()
        plot.title("Loss by optimizer step")
        for tag, color in [("train/loss", "cyan"), ("eval/loss", "yellow")]:
            if data.get(tag):
                steps, values = zip(*data[tag])
                plot.plot(steps, values, marker="braille", color=color, label=METRICS[tag])
        graph.refresh()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/t5-small-pilot"),
                        help="Training output directory (default: %(default)s)")
    Monitor(parser.parse_args().output_dir).run()


if __name__ == "__main__":
    main()

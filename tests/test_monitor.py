import asyncio
import json
from types import SimpleNamespace

from torch.utils.tensorboard import SummaryWriter

from dejargonizer import monitor


def test_live_updates(tmp_path):
    reader = monitor.LogReader(tmp_path)
    assert reader.read()[1] == {}
    with SummaryWriter(str(tmp_path / "runs" / "example")) as writer:
        writer.add_scalar("train/loss", 2, 50, walltime=100)
        writer.add_scalar("train/max_steps", 200, 50)
        writer.add_scalar("train/learning_rate", 0.0001, 50)
        writer.flush()
        assert reader.read()[1]["train/loss"] == [(50, 2)]
        writer.add_scalar("train/loss", 1, 100, walltime=125)
        writer.add_scalar("eval/loss", 1.5, 100)
        writer.flush()
        source, data = reader.read()
        assert source == "example"
        line = monitor.summary(data)
        assert "LR 0.0001" in line
        assert "Best 1.5" in line
        assert "50.0%" in line and "ETA 0:00:50" in line


def test_checkpoint_fallback(tmp_path):
    path = tmp_path / "checkpoint-5"
    path.mkdir()
    (path / "trainer_state.json").write_text(json.dumps({
        "global_step": 5, "max_steps": 20,
        "log_history": [{"step": 5, "loss": 3, "eval_loss": 2}],
    }))
    partial = tmp_path / "checkpoint-10"
    partial.mkdir()
    (partial / "trainer_state.json").write_text("{")
    source, data = monitor.LogReader(tmp_path).read()
    assert "checkpoint-5" in source
    assert "25.0%" in monitor.summary(data)
    assert data["eval/loss"] == [(5, 2)]


def test_gpu_status(monkeypatch):
    output = "0, 88, 5000, 6144, 65\n1, 99, 4500, 6144, 70\n"
    monkeypatch.setattr(monitor.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=output))
    result = monitor.gpu_status()
    assert "GPU 0" in result and "GPU 1" in result and "70°C" in result


def test_terminal_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "gpu_status", lambda: "offline")

    async def run():
        app = monitor.Monitor(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await app.workers.wait_for_complete()
            assert app.query_one("#gpu").display
            await pilot.press("g", "r")
            assert not app.query_one("#gpu").display
            await pilot.press("q")

    asyncio.run(run())

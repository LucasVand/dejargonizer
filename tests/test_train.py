import pytest
import torch
from transformers import Trainer, TrainingArguments

from datasets import Dataset

from dejargonizer.train import training_callbacks, validation_sample


@pytest.mark.parametrize(
    "rows, interval, patience, expected",
    [
        (17, 4, 0, [4, 8, 12, 16, 18]),
        (3, 1000, 5, [4]),
        (9, 2, 2, [2, 4, 6]),
        (9, 5, 0, [5, 10]),
    ],
)
def test_validation_schedule(tmp_path, rows, interval, patience, expected):
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, labels):
            return {"loss": (self.weight - labels).square().mean()}

    dataset = [{"labels": 0.0}] * rows
    trainer = Trainer(
        model=TinyModel(),
        args=TrainingArguments(
            output_dir=str(tmp_path),
            use_cpu=True,
            num_train_epochs=2,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            learning_rate=0.0,
            eval_strategy="steps",
            eval_steps=interval,
            save_steps=interval,
            save_strategy="steps",
            load_best_model_at_end=True,
            save_total_limit=2,
            report_to="none",
        ),
        train_dataset=dataset,
        eval_dataset=dataset[:1],
        callbacks=training_callbacks(patience),
    )
    trainer.train()
    assert [r["step"] for r in trainer.state.log_history if "eval_loss" in r] == expected
    assert len(list(tmp_path.glob("checkpoint-*"))) == min(2, len(expected))


def test_fixed_validation_sample():
    rows = Dataset.from_dict({"id": list(range(50))})
    sample = list(validation_sample(rows, 10, 42)["id"])
    assert len(set(sample)) == 10
    assert sample == list(validation_sample(rows, 10, 42)["id"])
    assert len(validation_sample(rows, 2000, 42)) == 50

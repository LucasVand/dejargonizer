"""Fine-tune T5-small on validated simplification pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import DEFAULT_MAX_TOKENS, SIMPLIFY_PREFIX

if TYPE_CHECKING:
    from datasets import Dataset


def load_examples(path: str | Path) -> dict[str, Dataset]:
    from datasets import Dataset

    groups: dict[str, list[dict[str, str]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    total_by_split = {split: 0 for split in groups}
    accepted_by_split = {split: 0 for split in groups}
    with Path(path).open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            split = item.get("split")
            if split not in groups:
                continue
            total_by_split[split] += 1
            if not item.get("issues"):
                accepted_by_split[split] += 1
                groups[split].append(
                    {"source": item["source"], "target": item["target"]}
                )
    if not groups["train"] or not groups["validation"]:
        raise ValueError(
            "Need accepted train and validation examples; "
            f"found total={total_by_split}, accepted={accepted_by_split}. "
            "Resume labeling until validation records are present."
        )
    return {split: Dataset.from_list(rows) for split, rows in groups.items() if rows}


def train(
    *,
    input_path: str | Path,
    output_dir: str,
    model: str,
    max_input_tokens: int,
    max_target_tokens: int,
    learning_rate: float,
    epochs: float,
    batch_size: int,
    gradient_accumulation_steps: int,
    seed: int,
) -> None:
    from transformers import (
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        T5ForConditionalGeneration,
        T5Tokenizer,
        set_seed,
    )

    datasets = load_examples(input_path)
    set_seed(seed)
    tokenizer = T5Tokenizer.from_pretrained(model)
    t5 = T5ForConditionalGeneration.from_pretrained(model)

    def tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        inputs = tokenizer(
            [f"{SIMPLIFY_PREFIX}{text}" for text in batch["source"]],
            max_length=max_input_tokens,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["target"],
            max_length=max_target_tokens,
            truncation=True,
        )
        inputs["labels"] = labels["input_ids"]
        return inputs

    tokenized = {
        split: dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
        for split, dataset in datasets.items()
    }
    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        predict_with_generate=True,
        report_to="none",
    )
    trainer = Seq2SeqTrainer(
        model=t5,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=t5),
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)


def main(*, default_input: str = "data/labeled/pilot.jsonl") -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune T5 on accepted training pairs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", dest="input_path", default=default_input, help="Pair JSONL file")
    parser.add_argument(
        "--output-dir", default="artifacts/t5-small-pilot", help="Model output directory"
    )
    parser.add_argument("--model", default="t5-small", help="T5 model or checkpoint to fine-tune")
    parser.add_argument(
        "--max-input-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Maximum source tokens"
    )
    parser.add_argument(
        "--max-target-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Maximum target tokens"
    )
    parser.add_argument("--learning-rate", type=float, default=0.0003, help="Learning rate")
    parser.add_argument("--epochs", type=float, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size")
    parser.add_argument(
        "--gradient-accumulation-steps", type=int, default=16, help="Batches per optimizer update"
    )
    parser.add_argument("--seed", type=int, default=42, help="Training seed")
    args = parser.parse_args()

    if min(args.max_input_tokens, args.max_target_tokens) < 1:
        parser.error("--max-input-tokens and --max-target-tokens must be positive")
    if min(args.batch_size, args.gradient_accumulation_steps) < 1:
        parser.error("--batch-size and --gradient-accumulation-steps must be positive")
    input_path = Path(args.input_path)
    if not input_path.is_file():
        parser.exit(1, f"error: labeled dataset not found: {input_path}\n")
    train(**vars(args))


def pilot_main() -> None:
    main(default_input="data/combined/pilot.jsonl")


def check_device() -> None:
    parser = argparse.ArgumentParser(description="Show the device selected for training.")
    parser.parse_args()

    import torch
    from transformers import TrainingArguments

    arguments = TrainingArguments(output_dir="artifacts/device-check", report_to="none")
    device = arguments.device
    print(f"PyTorch version: {torch.__version__}")
    print(f"MPS built: {torch.backends.mps.is_built()}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Trainer-selected device: {device}")
    print(f"Number of CUDA GPUs: {torch.cuda.device_count()}")

    if device.type == "mps":
        print("Training will use the Apple GPU through MPS.")
    elif device.type == "cuda":
        print("Training will use an NVIDIA GPU through CUDA.")
    else:
        print(f"Training will use {device}.")


if __name__ == "__main__":
    main()

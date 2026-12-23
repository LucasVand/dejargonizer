"""Fine-tune T5-small on validated simplification pairs."""

from __future__ import annotations

import argparse
import json
import warnings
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


def training_callbacks(patience: int):
    from transformers import EarlyStoppingCallback, TrainerCallback

    class FinalValidation(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            # Include short runs and the remainder after the last scheduled check.
            if state.global_step == state.max_steps:
                control.should_evaluate = control.should_save = control.should_log = True

    callbacks = [FinalValidation()]
    if patience:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))
    return callbacks


def validation_sample(dataset: Dataset, size: int, seed: int) -> Dataset:
    return dataset.shuffle(seed=seed).select(range(min(size, len(dataset))))


def quality_metrics(model, tokenizer, rows, max_input_tokens, max_target_tokens, sari, encoder):
    import textstat
    import torch

    from .evaluate import _evaluation_quality
    from .similarity import encode_full_texts, paired_cosine_similarity

    sources = list(rows["source"])
    references = list(rows["target"])
    predictions = []
    with torch.inference_mode():
        for source in sources:
            inputs = tokenizer(
                SIMPLIFY_PREFIX + source, return_tensors="pt",
                truncation=True, max_length=max_input_tokens,
            ).to(model.device)
            output = model.generate(
                **inputs, max_new_tokens=max_target_tokens, num_beams=4,
                no_repeat_ngram_size=3, repetition_penalty=1.2, early_stopping=True,
            )
            predictions.append(tokenizer.decode(output[0], skip_special_tokens=True).strip())

    scores = _evaluation_quality(sources, predictions, references, textstat)
    metrics = {
        "eval_readability_gain": scores["readability_improvement"],
        "eval_copy_rate": scores["unchanged_prediction_rate"],
        "eval_empty_rate": scores["empty_prediction_rate"],
        "eval_number_preservation": scores["source_numbers_preserved_rate"],
    }
    if sari is not None:
        metrics["eval_sari"] = sari.compute(
            sources=sources, predictions=predictions, references=[[r] for r in references]
        )["sari"]
    if encoder is not None:
        similarities = paired_cosine_similarity(
            encode_full_texts(encoder, sources), encode_full_texts(encoder, predictions)
        )
        metrics["eval_source_similarity"] = sum(similarities) / len(similarities)
    return metrics


def quality_tools():
    from .similarity import DEFAULT_SIMILARITY_MODEL

    try:
        import evaluate
        sari = evaluate.load("sari")
    except Exception as error:
        warnings.warn(f"Skipping SARI during training: {error}")
        sari = None
    try:
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(DEFAULT_SIMILARITY_MODEL, device="cpu")
    except Exception as error:
        warnings.warn(f"Skipping semantic similarity during training: {error}")
        encoder = None
    return sari, encoder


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
    eval_steps: int = 1000,
    validation_size: int = 2000,
    quality_every: int = 5,
    patience: int = 5,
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
    datasets["validation"] = validation_sample(datasets["validation"], validation_size, seed)
    validation = datasets["validation"]
    probe = validation.select(range(min(32, len(validation))))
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
    class SimplificationTrainer(Seq2SeqTrainer):
        tools = None

        def log(self, logs, *args, **kwargs):
            # Expose the planned duration before the first checkpoint is written.
            if "loss" in logs:
                logs = {**logs, "max_steps": self.state.max_steps}
            super().log(logs, *args, **kwargs)

        def evaluate(self, *args, **kwargs):
            metrics = super().evaluate(*args, **kwargs)
            if (quality_every and self.is_world_process_zero()
                    and self.state.global_step % (eval_steps * quality_every) == 0):
                if self.tools is None:
                    self.tools = quality_tools()
                try:
                    scores = quality_metrics(
                        self.model, tokenizer, probe, max_input_tokens, max_target_tokens,
                        *self.tools,
                    )
                except Exception as error:
                    warnings.warn(f"Skipping generated validation metrics: {error}")
                else:
                    self.log(scores)
                    metrics.update(scores)
            return metrics

    args = Seq2SeqTrainingArguments(
        seed=seed,
        warmup_ratio=0.05,
        weight_decay=0.01,
        output_dir=output_dir,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        logging_strategy="steps",
        logging_steps=min(50, eval_steps),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        report_to="tensorboard",
    )
    trainer = SimplificationTrainer(
        model=t5,
        callbacks=training_callbacks(patience),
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
    parser.add_argument("--learning-rate", type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--epochs", type=float, default=4, help="Number of training epochs")
    parser.add_argument(
        "--eval-steps", type=int, default=1000, help="Optimizer updates between validations"
    )
    parser.add_argument(
        "--validation-size", type=int, default=2000, help="Maximum fixed validation sample size"
    )
    parser.add_argument(
        "--quality-every", type=int, default=5, help="Generate every N validations (0 disables)"
    )
    parser.add_argument(
        "--patience", type=int, default=5, help="Checks without loss improvement (0 disables)"
    )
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
    if min(args.eval_steps, args.validation_size) < 1:
        parser.error("--eval-steps and --validation-size must be positive")
    if min(args.patience, args.quality_every) < 0:
        parser.error("--patience and --quality-every must be nonnegative")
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

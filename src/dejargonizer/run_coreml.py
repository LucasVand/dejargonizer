"""Run a greedy decoding check on an exported Core ML T5 model on macOS."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np


COMPUTE_MODES = {
    "ane": ("CPU_AND_NE", "CPU + Neural Engine"),
    "gpu": ("CPU_AND_GPU", "CPU + GPU"),
    "all": ("ALL", "Automatic"),
    "cpu": ("CPU_ONLY", "CPU only"),
}


def load_package(path: Path, show_plan: bool, *, compute_units: str = "ane"):
    import coremltools as ct

    units = getattr(ct.ComputeUnit, COMPUTE_MODES[compute_units][0])
    model = ct.models.MLModel(str(path), compute_units=units)
    if show_plan:
        from coremltools.models.compute_plan import MLComputePlan

        plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), units)
        operations = plan.model_structure.program.functions["main"].block.operations
        counts = Counter()
        for op in operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is not None:
                counts[type(usage.preferred_compute_device).__name__] += 1
        print(f"{path.stem} preferred device counts: {dict(counts)}")
    return model


def generate(text, tokenizer, encoder, decoder, config, *, metrics=None):
    started = perf_counter()
    tokens = tokenizer(
        config["prefix"] + text.strip(), return_tensors="np", truncation=True,
        max_length=config["source_length"], padding="max_length",
    )
    inputs = {key: tokens[key].astype(np.int32) for key in ("input_ids", "attention_mask")}
    encoder_start = perf_counter()
    hidden = encoder.predict(inputs)["hidden_states"]
    encoder_end = perf_counter()
    if not np.isfinite(hidden).all():
        raise ValueError("Encoder returned non-finite hidden states")
    ids = np.full((1, config["target_length"]), config["pad_id"], dtype=np.int32)
    ids[0, 0] = config["start_id"]
    output = []
    decoder_start = perf_counter()
    for index in range(config["target_length"]):
        logits = decoder.predict({
            "decoder_ids": ids, "position": np.array([index], dtype=np.int32),
            "hidden_states": hidden, "attention_mask": inputs["attention_mask"],
        })["logits"][0, :len(tokenizer)]
        if not np.isfinite(logits).all():
            raise ValueError(f"Decoder returned non-finite logits at position {index}")
        token = int(logits.argmax())
        if index == 0:
            first_decision = perf_counter()
        if token == config["eos_id"]:
            break
        output.append(token)
        if index + 1 < ids.shape[1]:
            ids[0, index + 1] = token
    decoder_end = perf_counter()
    result = tokenizer.decode(output, skip_special_tokens=True)
    if metrics is not None:
        elapsed = perf_counter() - started
        metrics.update(
            input_tokens=int(inputs["attention_mask"].sum()),
            output_tokens=len(output),
            decoder_steps=index + 1,
            hit_limit=token != config["eos_id"],
            latency_ms=elapsed * 1000,
            first_step_ms=(first_decision - started) * 1000,
            encoder_ms=(encoder_end - encoder_start) * 1000,
            decoder_ms=(decoder_end - decoder_start) * 1000,
        )
    return result


def main():
    from transformers import T5Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/coreml"))
    parser.add_argument("--compute-units", choices=COMPUTE_MODES, default="ane")
    parser.add_argument("--plan", action="store_true", help="Show preferred devices on macOS 14.4+")
    args = parser.parse_args()
    root = args.model_dir
    config = json.loads((root / "generation.json").read_text())
    tokenizer = T5Tokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    encoder = load_package(root / "Encoder.mlpackage", args.plan, compute_units=args.compute_units)
    decoder = load_package(root / "Decoder.mlpackage", args.plan, compute_units=args.compute_units)
    print(generate(args.text, tokenizer, encoder, decoder, config))


if __name__ == "__main__":
    main()

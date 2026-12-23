"""Export a local T5 checkpoint to fixed-shape Core ML programs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import SIMPLIFY_PREFIX


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder

    def forward(self, input_ids, attention_mask):
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                            return_dict=False)[0]


class Decoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.decoder
        self.head = model.lm_head
        self.scale = model.config.d_model ** -0.5 if model.config.tie_word_embeddings else 1.0

    def forward(self, decoder_ids, hidden_states, attention_mask, position):
        # Causal attention prevents the selected position from seeing the padding to its right.
        states = self.decoder(
            input_ids=decoder_ids, encoder_hidden_states=hidden_states,
            encoder_attention_mask=attention_mask, use_cache=False, return_dict=False,
        )[0]
        current = torch.index_select(states, 1, position).squeeze(1)
        return self.head(current * self.scale)


class _FiniteAttentionMask(torch.overrides.TorchFunctionMode):
    """Keep T5's float32 masking sentinel finite after conversion to FP16."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        # T5 multiplies its padding mask by float32.min. In FP16, 0 * -inf
        # yields NaN on some backends. -10000 still gives zero softmax weight.
        def finite(value):
            if isinstance(value, float) and value == torch.finfo(torch.float32).min:
                return -10000.0
            return value

        return func(*(finite(v) for v in args),
                    **{k: finite(v) for k, v in (kwargs or {}).items()})


def convert(module, inputs, output_name, path):
    import coremltools as ct

    with _FiniteAttentionMask():
        traced = torch.jit.trace(module.eval(), tuple(inputs.values()), check_trace=False)
    program = ct.convert(
        traced, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS16,
        inputs=[ct.TensorType(name=name, shape=tuple(value.shape), dtype=value.numpy().dtype.type)
                for name, value in inputs.items()],
        outputs=[ct.TensorType(name=output_name, dtype=np.float32)],
        compute_precision=ct.precision.FLOAT16, skip_model_load=True,
    )
    program.save(str(path))


@torch.no_grad()
def export(checkpoint: Path, output: Path, source_length: int, target_length: int):
    from transformers import T5ForConditionalGeneration, T5Tokenizer

    if output.exists():
        raise ValueError(f"Choose a new output directory: {output} already exists")
    if not checkpoint.is_dir():
        raise ValueError(f"Missing local checkpoint: {checkpoint}")
    if min(source_length, target_length) < 2:
        raise ValueError("Both token limits must be at least two")
    tokenizer = T5Tokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = T5ForConditionalGeneration.from_pretrained(checkpoint, local_files_only=True).eval()
    config = model.config
    example = tokenizer(SIMPLIFY_PREFIX + "The experiment measured temperature.",
                        max_length=source_length, truncation=True, padding="max_length",
                        return_tensors="pt")
    source = {name: example[name].int() for name in ("input_ids", "attention_mask")}
    hidden = Encoder(model)(**source)
    ids = torch.full((1, target_length), config.pad_token_id, dtype=torch.int32)
    ids[0, 0] = config.decoder_start_token_id
    decoder = dict(decoder_ids=ids, hidden_states=hidden, attention_mask=source["attention_mask"],
                   position=torch.tensor([0], dtype=torch.int32))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "export"
        root.mkdir()
        convert(Encoder(model), source, "hidden_states", root / "Encoder.mlpackage")
        convert(Decoder(model), decoder, "logits", root / "Decoder.mlpackage")
        tokenizer.save_pretrained(root / "tokenizer")
        metadata = dict(prefix=SIMPLIFY_PREFIX, source_length=source_length,
                        target_length=target_length, start_id=config.decoder_start_token_id,
                        eos_id=config.eos_token_id, pad_id=config.pad_token_id)
        (root / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n")
        root.rename(output)
    print(f"Saved Core ML models and tokenizer to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/t5-small-pilot"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/coreml"))
    parser.add_argument("--source-length", type=int, default=512)
    parser.add_argument("--target-length", type=int, default=128)
    args = parser.parse_args()
    try:
        export(args.checkpoint, args.output_dir, args.source_length, args.target_length)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

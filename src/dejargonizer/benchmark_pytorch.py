"""Measure single-request PyTorch performance on CPU, Apple MPS or CUDA."""

from time import perf_counter

import torch

from . import DEFAULT_MAX_TOKENS, SIMPLIFY_PREFIX
from .benchmark import arguments, measure, run


def devices():
    available = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if torch.backends.mps.is_available():
        available.append("mps")
    return [*available, "cpu"]


def synchronize(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elif device == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def request(model, tokenizer, text, device, max_tokens):
    start = perf_counter()
    inputs = tokenizer(SIMPLIFY_PREFIX + text.strip(), max_length=DEFAULT_MAX_TOKENS,
                       truncation=True, return_tensors="pt").to(device)
    synchronize(device)
    encoder_start = perf_counter()
    hidden = model.encoder(**inputs)
    synchronize(device)
    encoder_end = perf_counter()
    token = torch.tensor([[model.config.decoder_start_token_id]], device=device)
    output = []
    cache = None
    decoder_start = perf_counter()
    for index in range(max_tokens):
        result = model(encoder_outputs=hidden, attention_mask=inputs.attention_mask,
                       decoder_input_ids=token, past_key_values=cache, use_cache=True)
        cache = result.past_key_values
        token = result.logits[:, -1, :len(tokenizer)].argmax(dim=-1, keepdim=True)
        value = token.item()  # Wait for this device's token before checking EOS.
        if index == 0:
            first = perf_counter()
        if value == model.config.eos_token_id:
            break
        output.append(value)
    end = perf_counter()
    tokenizer.decode(output, skip_special_tokens=True)
    return {
        "latency_ms": (perf_counter() - start) * 1000,
        "input_tokens": inputs.input_ids.shape[1], "output_tokens": len(output),
        "decoder_steps": index + 1, "hit_limit": len(output) == max_tokens,
        "first_step_ms": (first - start) * 1000,
        "encoder_ms": (encoder_end - encoder_start) * 1000,
        "decoder_ms": (end - decoder_start) * 1000,
    }


def benchmark(root, text, runs, warmup, device, *, max_tokens):
    from transformers import T5ForConditionalGeneration, T5Tokenizer

    label = device
    if device.startswith("cuda"):
        label += " " + torch.cuda.get_device_name(device)
    print(f"Loading {root} ({label})", flush=True)
    start = perf_counter()
    tokenizer = T5Tokenizer.from_pretrained(root, local_files_only=True)
    model = T5ForConditionalGeneration.from_pretrained(root, local_files_only=True).eval().to(device)
    synchronize(device)
    load_ms = (perf_counter() - start) * 1000
    stats = measure(label, runs, warmup, load_ms,
                    lambda: request(model, tokenizer, text, device, max_tokens))
    return {"torch": str(torch.__version__), "max_tokens": max_tokens, **stats}


def main():
    from functools import partial

    parser = arguments(__doc__, "artifacts/t5-small")
    available = devices()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--device", choices=available, default=available[0])
    modes.add_argument("--compare", action="store_true", help="Test each available device separately")
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    run(parser, args, available if args.compare else [args.device],
        partial(benchmark, max_tokens=args.max_tokens))


if __name__ == "__main__":
    main()

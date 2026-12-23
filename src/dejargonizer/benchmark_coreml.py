"""Measure single-request Core ML performance on this Mac."""

import json
import platform
from time import perf_counter

from .benchmark import arguments, measure, run
from .run_coreml import COMPUTE_MODES, generate, load_package


def benchmark(root, text, runs, warmup, compute_units):
    import coremltools
    from transformers import T5Tokenizer

    config = json.loads((root / "generation.json").read_text())
    mode = COMPUTE_MODES[compute_units][1]
    print(f"Loading {root} ({mode})", flush=True)
    start = perf_counter()
    tokenizer = T5Tokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    encoder = load_package(root / "Encoder.mlpackage", False, compute_units=compute_units)
    decoder = load_package(root / "Decoder.mlpackage", False, compute_units=compute_units)
    load_ms = (perf_counter() - start) * 1000

    def request():
        sample = {}
        generate(text, tokenizer, encoder, decoder, config, metrics=sample)
        return sample

    return {"coremltools": coremltools.__version__, **measure(mode, runs, warmup, load_ms, request)}


def main():
    parser = arguments(__doc__, "artifacts/coreml")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compute-units", choices=COMPUTE_MODES, default="ane")
    modes.add_argument("--compare", action="store_true", help="Benchmark all four compute modes")
    args = parser.parse_args()
    if platform.system() != "Darwin":
        parser.error("Core ML inference requires macOS")
    if not (args.model_dir / "generation.json").is_file():
        parser.error(f"Missing generation.json in {args.model_dir}. Run export-coreml first.")
    run(parser, args, COMPUTE_MODES if args.compare else [args.compute_units], benchmark)


if __name__ == "__main__":
    main()

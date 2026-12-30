# Dejargonizer

Dejargonizer rewrites technical English in simpler English. The project uses a streamed sample
of arXiv abstracts, generates simplified targets with Ollama, fine-tunes
Google's `t5-small`, and evaluates the resulting model.

## Setup

Use Python 3.13 for the shared training, evaluation and export environment.
On Apple silicon Macs this setup includes Core ML Tools. Linux installs skip
the Mac-specific dependencies. Run these commands from the repository root.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Installing the package adds the commands below to the virtual environment. Activate it in each
new terminal and run the commands from the repository root to use the default paths.

The dataset in `data/new/` uses Git LFS. After cloning, install Git LFS and run
`git lfs pull` from the repository root to download it.

## Commands

Every command accepts `--help`. Use `python -m pytest` to run the unit tests.

### `fetch-data`

Streams and samples a bounded set of arXiv abstracts. Pass the JSONL output path as the
first positional argument.

```bash
fetch-data data/interim/abstracts.jsonl
```

You can also run `python fetch-data.py data/interim/abstracts.jsonl` from the repository root.

The default run skips 200,000 records in the deterministic shuffled stream, scans up to
200,000 more, and keeps up to 20,000.

Use `--dataset`, `--split`, and `--revision` to select the upstream dataset.
`--min-words`, `--max-words`, and the word-based `--max-source-tokens` limit abstract length.
`--max-source-tokens` defaults to 512.
The command assigns the sampled records to local train, validation, and test splits.

Pass `--direction forward` to scan from the first record or `--direction back` to scan from
the last. With either direction, `--offset` defaults to zero and skips records from that
starting end before filtering. The output keeps the scan order.

```bash
fetch-data data/interim/abstracts-back.jsonl --direction back --offset 1000 --sample-size 100
```

Backward scans use Parquet row groups from the requested revision when it stores Parquet files.
For other formats, including the default arXiv dataset, they use Hugging Face's complete Parquet
export of `main`.

By default, the sampler uses approximately equal quotas for slices of one through eight
sentences and for full abstracts. `--no-chunks` keeps full abstracts. To tune chunking, pass
`--max-sentences` or use `--quota-percentages` with nine percentages that sum to 100, one for
each sentence count from one through eight and one for full abstracts.

Use a different output file and a non-overlapping scan window for each sample. For shuffled
sampling, keep the dataset revision, seed, and shuffle buffer the same.

```bash
fetch-data data/interim/sample-a.jsonl --offset 0 --sample-size 1000 --max-scan-records 10000
fetch-data data/interim/sample-b.jsonl --offset 10000 --sample-size 1000 --max-scan-records 10000
```

### `check-overlap`

Compare two or more fetch-data JSONL files. The command reports shared record IDs and shared
paper IDs for every pair of files, so different chunks from the same abstract still count as
paper overlap. Add `--show-ids` to list the matching IDs.

```bash
check-overlap data/interim/sample-a.jsonl data/interim/sample-b.jsonl --show-ids
```

### `generate-pairs`

Generates simplified source/target pairs. It is resumable: existing records are identified by
source hash and skipped.

By default, the command uses Ollama at `http://localhost:11434` with `llama3.1:8b`.

```bash
generate-pairs --input data/interim/abstracts.jsonl
```

Use `--split train`, `--validation`, or `--test` to label one split.

```bash
generate-pairs --input data/interim/abstracts.jsonl --validation
generate-pairs --input data/interim/abstracts.jsonl --test
```

Pass one or more Ollama base URLs with `--endpoints`. Each endpoint must have the selected
model available. The labeler keeps one request in flight per endpoint and assigns the next
record to whichever endpoint is free.

```bash
generate-pairs --input data/interim/abstracts.jsonl --output data/labeled/abstracts.jsonl \
  --model qwen3:4b-instruct --endpoints http://localhost:11434 http://localhost:11435
```

The terminal display shows a progress bar, estimated time remaining, elapsed time, and overall
throughput. Each endpoint shows its request rate, successes, failures, and whether it is busy,
idle, or waiting to retry. The `retry in` field counts down for each waiting endpoint and shows
`--` for the other endpoints. Redirected output flushes a new snapshot every second by default.
Use `--progress-interval` to change how often it updates.

```bash
generate-pairs --input data/interim/abstracts.jsonl > generate-pairs.log 2>&1
```

Follow the log in another terminal with `tail -f generate-pairs.log`.

Add `--live-log` to refresh just the progress panel when watching with `tail -f`. Each status
line uses one terminal row. Redirect stderr separately to keep warnings in a plain-text log.

```bash
generate-pairs --input data/interim/abstracts.jsonl --live-log \
  > generate-pairs.live.log 2> generate-pairs.errors.log
```

Watch the panel in another terminal with `tail -f generate-pairs.live.log`.

The command writes labels to one JSONL file in completion order. HTTP errors and timeouts send
the record back to the shared queue and put the endpoint on a retry delay. The delay starts at
`--retry-delay` seconds (default 2), grows with the square of the consecutive failure count,
and tops out at `--max-retry-delay` seconds (default 240). A successful reply resets the delay.
Retries continue while records are pending. After an interruption, rerun with the same output
file to resume from the saved labels.

`--temperature` and `--max-tokens` control generation. The token limit defaults to 512.
The default rewrite prompt is `v2`. Use `--prompt v1` for the original prompt or
`--prompt v3` for short sentences with more explicit instructions to preserve measurements,
equations, and the direction of comparisons. Each new pair records the selected version.
Use separate output files when comparing prompts on the same sources. When resuming a file
that already contains another prompt version, the command warns about the mixed versions
and skips the sources already labeled.

The default label output is `data/labeled/pilot.jsonl`.

Each pair includes the source, target, split, provider, model, prompt version, source hash, and
validation issues. If Ollama responds without a usable label, the row is recorded with
`issues: ["labeling_error"]`. Remove that row before retrying it.

### `evaluate-pairs`

Compare labels generated by different models or prompts on the same source abstracts.
The command groups rows by input file, model, and prompt version, then matches records by
their `id`. Rows without an ID match other ID-less rows by exact source text. It reports
coverage and label failures on matched records and scores those with usable labels from
every run. If a shared ID has different source text, the report flags it and scores each
rewrite against its own original.

```bash
evaluate-pairs data/labeled/llama.jsonl data/labeled/qwen.jsonl \
  --length-tolerance 20 --semantic --report data/labeled/pair-evaluation.json
```

- **Vocabulary.** Measures changes in word frequency and counts rare source words in edits
  that introduce more common vocabulary. It reports rare-word deletions separately.
- **Sentence structure.** Reports words per sentence, changes in sentence count, and the share
  of source sentences copied verbatim after normalizing case and punctuation.
- **Length.** Reports the target-to-source word-count ratio and the share of pairs within the
  chosen tolerance. The default tolerance is ±20%.
- **Preservation.** Checks whether the same numeric values, signs, and percentages remain.
  It also reports unchanged rewrites and the labeler's existing quality flags.
- **Semantic similarity.** With `--semantic`, compares each rewrite with its original using
  Sentence Transformers embeddings and reports mean cosine similarity and the share below
  `--semantic-threshold` (0.70 by default). Long texts are encoded in chunks so the score
  includes the full text. The encoder may download on first use.

Pass `--split test` to compare one split. Numeric averages show sample standard deviation
when at least two pairs contribute to the metric. Percentage spreads use percentage points
(`pp`). Totals and percentages of pairs meeting a condition are shown as single values.
The optional JSON report includes per-metric sample counts, per-pair scores, and source line
numbers. Read semantic similarity alongside the number and length checks. A rewrite can stay
on the same topic while changing a fact.

### `check-similarity`

Checks the labeled source/target pairs with Sentence Transformers:

```bash
check-similarity
```

It compares the original source with the generated target, not the fine-tuned T5 output. It
prints every pair below the threshold and writes:

```text
data/labeled/similarity.json
```

### `verify-pairs`

Checks that the generated JSONL pair file is structurally valid:

```bash
verify-pairs
```

By default, it writes `data/labeled/pilot.repaired.jsonl`, omits exact duplicate records from
the copy, and validates the copy. Pass `--input data/labeled/pilot.jsonl` to check the original
directly. The checker validates JSON syntax, required fields, field types, split names,
non-empty source and target text, source hashes, and duplicate IDs. It exits with a nonzero
status and reports line numbers when it finds errors.

### `combine-pairs`

Combines generated pair files into one output file without modifying either input:

```bash
combine-pairs data/labeled/pilot-a.jsonl data/labeled/pilot-b.jsonl \
  --output data/combined/pilot.jsonl
```

Inputs are checked before combining. When records share an ID or source hash, the first occurrence
wins: duplicates later in the same file or in later input files are skipped, even when their
targets differ. Malformed records and other invalid pair-file errors stop the merge without
replacing the output.

### `train`

Fine-tunes T5 on accepted training and validation pairs.

```bash
train
```

The default input is `data/combined/pilot.jsonl`, and the default base model is `t5-small`.
Pass `--input`, `--model`, or `--output-dir` to override these choices. By default, the
model and tokenizer are saved to `artifacts/t5-small-pilot/`, with intermediate checkpoints
under `checkpoint-*`.

Training runs for up to four epochs with a learning rate of 0.0001, 5% warmup,
and 0.01 weight decay. Steps count optimizer updates after gradient accumulation.
Training logs loss every 50 steps and validates every 1,000 steps plus the final
step. Validation uses a fixed seeded sample of up to 2,000 accepted validation pairs.
Each check saves a checkpoint. Training keeps the best and latest checkpoints,
stops after five consecutive checks without improvement, and exports the model
with the lowest validation loss. Set `--patience 0` to disable early stopping.

Every fifth scheduled check (5,000 steps by default), training generates outputs
for the same 32 validation examples or fewer. It logs readability change, copy
rate, empty output rate, and number preservation. SARI and MiniLM source similarity
require model or metric downloads on first use. Unavailable tools produce warnings.
These scores are for monitoring only. Set `--quality-every 0` to skip generation.

```bash
train --input data/labeled/pilot.jsonl --output-dir artifacts/custom \
  --epochs 4 --eval-steps 1000 --validation-size 2000 --quality-every 5 \
  --batch-size 2 --gradient-accumulation-steps 8
```

Use `--learning-rate` and `--seed` to adjust training. `--max-input-tokens` and
`--max-target-tokens` both default to 512. Hold out test pairs for final evaluation.

### Monitor training over SSH

In a second SSH session on the training machine, activate the same environment
and run these commands from the project directory. The install is only needed
once after updating the project.

```bash
python -m pip install -e .
monitor --output-dir artifacts/t5-small-pilot
```

Use the same output directory as `train`. The dashboard follows the most recently
updated TensorBoard run every five seconds. It plots training and validation loss
by optimizer step and shows the best validation loss and latest quality metrics.
New runs report the planned step count. Speed and ETA use up to ten recent logging
intervals, so validation pauses can affect the estimate. Before the first log,
the dashboard waits. If there are no events, it reads the latest valid checkpoint
and updates only when checkpoints are saved.

Press **g** to toggle utilization, VRAM and temperature for all GPUs reported by
`nvidia-smi`, **r** to refresh or **q** to close the dashboard. Training continues
independently. No web server or port forwarding is needed.

### Monitor training with TensorBoard

New training runs automatically write TensorBoard events under `<output-dir>/runs/`.
If you installed the project before TensorBoard was added, run `python -m pip install -e .`
in your training environment. In a second terminal on the training machine, run

```bash
tensorboard --logdir artifacts/t5-small-pilot/runs
```

Open [TensorBoard](http://localhost:6006) and select **Scalars**. Filter by
`loss` to see `train/loss` and `eval/loss`. With the defaults, the first training
point appears at step 50 and the first validation point at step 1,000, or at
the final step for shorter runs. Generated metrics such as `eval/sari` appear
after the first quality check. For a custom `--output-dir`, use its `runs`
subdirectory instead. For a remote machine, forward port 6006 over SSH.

### `check-training-device`

Shows which device Transformers will use for training and reports MPS and CUDA availability.

```bash
check-training-device
```

### `evaluate`

Run `evaluate` to score `artifacts/t5-small-pilot` on `data/combined/pilot.jsonl`.
Only rows explicitly marked `test` with no issues and usable source and target text
are evaluated. Training, validation and unsplit rows are ignored.

```bash
evaluate --input data/new/final-60k.jsonl --checkpoint artifacts/t5-small-pilot \
  --report artifacts/test-evaluation.json --semantic
```

A progress bar tracks generation. The terminal compares the model with the reference
simplifications using the same metrics as `evaluate-pairs`. The table uses matched
usable outputs. Empty or unusable predictions count as failures and still contribute
to SARI, which compares all predictions with their references. If the SARI metric
cannot be loaded, its score is null and a warning appears in the terminal.

The JSON report defaults to `artifacts/test-evaluation.json` and contains only aggregate
scores, sample standard deviations and counts. No predictions, original text,
references, IDs or per-pair records are saved. Choose a different `--report` path
to keep separate runs. Use `--semantic` for MiniLM similarity, `--semantic-threshold`
to adjust its cutoff (0.70) and `--length-tolerance` for the length margin (20 percent).
Run `evaluate` once, directly from the shell. By default it loads one checkpoint copy per
visible CUDA GPU, assigns the next test pair to each free worker, and combines results
into one progress display and one report. Optional semantic scoring also distributes
batches across GPUs. Each GPU must fit its own model. To restrict evaluation to
two GPUs, use `CUDA_VISIBLE_DEVICES=0,1 evaluate`. Without CUDA the default is CPU.
Use `--device cpu` or `--device mps` to override automatic selection.

Use `evaluate --workers-per-gpu 2` to run two independent copies of the same
checkpoint per CUDA GPU. Four GPUs can then process up to eight pairs concurrently.
Each extra worker needs VRAM for its model and CUDA context. Compare pairs per
second with the default and reduce the worker count if memory runs low.
CPU and MPS evaluation use one worker.

### `simplify`

Runs the saved model on one input:

```bash
simplify "A core challenge of multi-robot interactions is collision avoidance"
```

The checkpoint is loaded from `artifacts/t5-small-pilot`. Inference accepts up to 512 input
tokens and generates up to 512 new tokens per rewrite.

### Export T5 to Apple Core ML

On an Apple silicon Mac, activate the project environment from Setup. Point
`--checkpoint` at the complete local model directory, including its tokenizer.

```bash
source .venv/bin/activate
export-coreml --checkpoint artifacts/t5-small --output-dir artifacts/coreml
run-coreml --model-dir artifacts/coreml --plan "The participants exhibited increased fatigue."
```

Use a fresh output directory for each export. The two FP16 ML Programs target
iOS 16 / macOS 13 or later. The optional `--plan` flag requires macOS 14.4 or
later and shows preferred operation placement for CPU and Neural Engine.
Operation counts do not measure time. Use Xcode’s Core ML performance report
on the target device to check placement and speed.

For an Apple app, add both packages to Xcode and bundle the tokenizer and
`generation.json`. The Python runner demonstrates the host-side decoding loop.

1. Prepend the saved prefix and tokenize with the exported T5 tokenizer.
   Run `Encoder.mlpackage` once with padded Int32 `input_ids` and `attention_mask`.
2. Start `decoder_ids` with the saved start ID and right-pad with the pad ID.
   Call `Decoder.mlpackage` with these IDs, encoder `hidden_states`, the source
   mask and a one-element Int32 `position` starting at zero.
3. Select the next token from `logits`, append it to the decoder input, and
   advance the position until EOS or the output limit. Decode the generated IDs.

Batch size is one. Set `--source-length` (default 512) and `--target-length`
(default 128) at export time. Shorter shapes reduce work. The decoder recomputes
the fixed-length sequence each step without a KV cache. The runner uses greedy
decoding, so results can differ from the project's four-beam `simplify` command.

### Run the exported T5-small model from Swift on macOS

From the repository root, install SentencePiece once and run the script with
the Swift toolchain from Xcode or the Command Line Tools. Python is not required.

```bash
brew install sentencepiece
swift scripts/simplify.swift "The participants exhibited increased fatigue."
```

The optional second argument is the export directory (default `artifacts/coreml`).
The script calls `spm_encode` and `spm_decode` with the exported vocabulary and
runs greedy decoding in Swift with Core ML's CPU and Neural Engine configuration.
It compiles the two packages at startup, so command-line runtime includes setup.

### Dejargonize microphone speech in real time from Swift

`scripts/dejargonize_mic.swift` listens on the default microphone, transcribes on-device with
Apple Speech, and rewrites technical speech with the Core ML T5 model in `artifacts/coreml`.
It needs `sentencepiece` (`brew install sentencepiece`) and a Core ML export (see
[Export T5 to Apple Core ML](#export-t5-to-apple-core-ml)). Both speech recognition and T5
inference run locally; audio stays on the Mac unless you pass `--allow-network-speech`.

```bash
swift scripts/dejargonize_mic.swift
swift scripts/dejargonize_mic.swift --show-original   # also print the raw transcript
```

On the first run the script compiles an optimized, ad-hoc signed binary with an embedded
`Info.plist` into `~/Library/Caches/dejargonizer/bin` and re-executes it. That gives the tool
its own entries in System Settings → Privacy & Security under Microphone and Speech
Recognition (grant access if prompted) and keeps permissions working inside `tmux`. Later
launches reuse that binary and cached `.mlmodelc` models in `~/Library/Caches/dejargonizer/coreml`,
which load in about 0.15s. Pass `--no-bootstrap` to run directly inside the Swift interpreter.

How the rolling context window works:

- Uncommitted transcript words are kept in a window bounded by `--window-seconds` (default 20s)
  and a token budget below the model's input limit. Committed or evicted words roll out and
  late speech-recognition callbacks cannot re-emit them.
- Sentence-ending punctuation, size limits (`--max-chunk-seconds`, default 10s), and silence pauses
  detected from microphone volume (`--pause-seconds`, default 0.5s) commit stable phrases. Brief
  pauses with fewer than 5 words or ending in a dangling word (`"in an"`, `"of"`) stay in the window
  so one sentence spoken with thinking pauses is not split into tiny fragments (unless the pause
  lasts 1.6s+, marking a real end of turn). Very short unpunctuated fragments are printed verbatim
  instead of sent to T5, which tends to hallucinate on 1-2 word inputs. Each committed line is
  written once to stdout and never rewritten.
- Between commits, the unfinished phrase is re-simplified into an updating `live ›` preview line
  on stderr (one inference at a time, refreshed every `--refresh-seconds`, default 0.6s).
- Recognition tasks rotate automatically (`--task-seconds`, default 45s) before Apple's per-task
  time limit. A 1-second audio primer and overlap deduplication bridge context across rotations.

Press Ctrl+C once to transcribe and simplify the remaining buffered speech before exiting;
press it twice to quit immediately. Useful checks and options:

```bash
swift scripts/dejargonize_mic.swift --help
swift scripts/dejargonize_mic.swift --self-test              # rolling-window checks + model check (no mic)
swift scripts/dejargonize_mic.swift --duration 30            # stop automatically after 30s
swift scripts/dejargonize_mic.swift --audio-file talk.wav    # stream a WAV/AIFF/CAF file instead of mic
```

If nothing appears while you speak:

- Run `swift scripts/dejargonize_mic.swift --verbose`. Every two seconds it logs microphone
  peak RMS (`peakRMS`), plus raw recognized words as `window=[...]` and any speech errors.
  `peakRMS` above roughly `0.02` while talking means audio is reaching the script; zero or near-zero
  levels point to input device, input volume, or Microphone permission settings.
- Check System Settings → Privacy & Security → Microphone and Speech Recognition (look for
  `dejargonize-mic` or your terminal) and System Settings → Sound → Input for the active microphone.
- Live previews use rolling context and take about a second of speech before appearing; phrases
  commit on pauses of about `--pause-seconds` (default 0.5s) or at size limits.

Rewrites come from the same fine-tuned `t5-small` as `simplify`, so output quality depends on
transcription accuracy and the model's limits on technical text. Review high-stakes rewrites.

### Benchmark Core ML and PyTorch

Run each command separately on an idle machine. Both default to the same short
input, two warm-ups and ten measured requests. Use `--text` for your own input,
`--warmup` to change the warm-up count and `--runs` to collect more samples.
Omit `--report` for terminal output only.

```bash
benchmark-coreml --compare --report artifacts/coreml-benchmark.json
benchmark-pytorch --compare --report artifacts/pytorch-benchmark.json
```

- Core ML loads `artifacts/coreml`. Use `--compute-units ane` (default), `gpu`,
  `cpu` or `all` to time one mode. The same option works with `run-coreml`.
  Both `ane` and `gpu` permit CPU fallback. The `all` setting lets Core ML
  choose placement. Older exports that return non-finite values on GPU or CPU
  should be re-exported to a fresh directory with the updated FP16 mask handling.
- PyTorch loads `artifacts/t5-small`. Use `--device cpu`, `--device mps` or
  `--device cuda:0` when available. By default it picks the first available
  accelerator, then CPU. Comparison tests each device individually.
- Set `--model-dir` to change the model for either command. Both use greedy
  decoding. PyTorch uses a KV cache and unpadded inputs. Core ML uses the
  exported fixed shapes. Match PyTorch's `--max-tokens` (default 128) to the
  Core ML target length when comparing different exports.

Load time covers the tokenizer and model after library imports. First request
time is shown separately. Measured latency includes tokenization, generation
and decoding. First-step time includes encoding and the first token decision.
Throughput counts generated tokens excluding EOS over total measured request
time. Decoder steps include EOS. Compare output counts and limit hits alongside
speed. These are single-request timings for the selected input. JSON reports
contain performance statistics and machine information, with no generated text.

### `prompt`

Starts an interactive session with the same checkpoint.

```bash
prompt
```

## Restarting and rebuilding data

### Resume an interrupted pair-generation run

Run the same command again:

```bash
generate-pairs --input data/interim/abstracts.jsonl
```

It skips source hashes already present and continues with pending records. To resume only a
specific split:

```bash
generate-pairs --input data/interim/abstracts.jsonl --validation
generate-pairs --input data/interim/abstracts.jsonl --test
```

### Relabel existing source records

To keep the same arXiv source records but generate new targets with a new model or prompt, remove
only the labeled outputs:

```bash
rm -f data/labeled/pilot.jsonl
rm -f data/labeled/similarity.json
generate-pairs --input data/interim/abstracts.jsonl
```

### Create a completely new source dataset

To apply new dataset, filtering, quota, or sampling options:

```bash
rm -f data/interim/abstracts.jsonl
rm -f data/labeled/pilot.jsonl
rm -f data/labeled/similarity.json
rm -rf artifacts/t5-small-pilot
```

Then recreate the source records and labels:

```bash
fetch-data data/interim/abstracts.jsonl
generate-pairs --input data/interim/abstracts.jsonl
generate-pairs --input data/interim/abstracts.jsonl --validation
generate-pairs --input data/interim/abstracts.jsonl --test
```

Only remove `artifacts/t5-small-pilot` if you also want to discard the old trained model. The
`data/` and `artifacts/` directories are ignored by Git.

## Typical end-to-end workflow

```bash
# 1. Stream and sample abstracts.
fetch-data data/interim/abstracts.jsonl

# 2. Generate train pairs, then the held-out splits.
generate-pairs --input data/interim/abstracts.jsonl --split train
generate-pairs --input data/interim/abstracts.jsonl --validation
generate-pairs --input data/interim/abstracts.jsonl --test

# 3. Review semantic similarity of labels.
check-similarity

# 4. Fine-tune T5-small on this run's pair file.
train --input data/labeled/pilot.jsonl

# 5. Evaluate and run inference.
evaluate --input data/labeled/pilot.jsonl
simplify "Technical text to simplify"
```

## Important files

```text
data/interim/abstracts.jsonl       Streamed source records from the example above
data/labeled/pilot.jsonl           Source/target training pairs
data/labeled/similarity.json       Label similarity report
data/combined/pilot.jsonl          Combined pairs used by train and evaluate
artifacts/t5-small-pilot/          Trained model and checkpoints
```

Never commit `.env`, API tokens, generated datasets, model artifacts, or `.venv`.

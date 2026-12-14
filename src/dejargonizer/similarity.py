"""Check semantic similarity between labeled source and target text pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer
    from torch import Tensor

DEFAULT_SIMILARITY_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SIMILARITY_THRESHOLD = 0.70


def _encode(model: SentenceTransformer, texts: list[str], batch_size: int) -> Tensor:
    return model.encode(
        texts,
        batch_size=batch_size,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def encode_full_texts(
    model: SentenceTransformer, texts: list[str], batch_size: int = 32
) -> Tensor:
    """Pool token-weighted chunk embeddings for texts beyond the encoder window."""
    import torch

    tokenizer = model.tokenizer
    max_tokens = model.max_seq_length - tokenizer.num_special_tokens_to_add(pair=False)
    if max_tokens < 1:
        raise ValueError("The similarity encoder has no token space for input text")
    embeddings = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        token_offsets = tokenizer(
            batch, add_special_tokens=False, truncation=False,
            return_offsets_mapping=True, verbose=False,
        )["offset_mapping"]
        chunks = []
        weights_by_text = []
        for text, offsets in zip(batch, token_offsets):
            if len(offsets) <= max_tokens:
                chunks.append(text)
                weights_by_text.append([1])
                continue

            weights = []
            first = 0
            while first < len(offsets):
                end = min(first + max_tokens, len(offsets))
                chunk = text[offsets[first][0] : offsets[end - 1][1]]
                # Slicing through a word can change its tokenization at the new boundary.
                while len(tokenizer.encode(chunk, add_special_tokens=False, verbose=False)) > max_tokens:
                    end -= 1
                    if end == first:
                        raise ValueError("Could not fit a text chunk into the similarity encoder")
                    chunk = text[offsets[first][0] : offsets[end - 1][1]]
                chunks.append(chunk)
                weights.append(end - first)
                first = end
            weights_by_text.append(weights)

        chunk_embeddings = _encode(model, chunks, batch_size)
        position = 0
        for weights in weights_by_text:
            end = position + len(weights)
            vectors = chunk_embeddings[position:end]
            if len(weights) == 1:
                embeddings.append(vectors[0])
            else:
                chunk_weights = vectors.new_tensor(weights)[:, None]
                embeddings.append((vectors * chunk_weights).sum(dim=0) / sum(weights))
            position = end
    return torch.stack(embeddings)


def paired_cosine_similarity(source_embeddings: Tensor, target_embeddings: Tensor) -> list[float]:
    from sentence_transformers import util

    return util.pairwise_cos_sim(source_embeddings, target_embeddings).clamp(-1, 1).tolist()


def check_labeled_similarity(
    input_path: str | Path,
    model_name: str = DEFAULT_SIMILARITY_MODEL,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Score labeled source/target pairs, not tuned-model inference output."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    from sentence_transformers import SentenceTransformer

    rows = [
        json.loads(line)
        for line in Path(input_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    valid_rows = [
        row for row in rows
        if row.get("source") and row.get("target")
        and "labeling_error" not in row.get("issues", [])
    ]
    if not valid_rows:
        raise ValueError("No labeled source/target pairs available for similarity checking")

    print(f"Loading similarity model: {model_name}", flush=True)
    model = SentenceTransformer(model_name)
    scores: list[float] = []
    for start in range(0, len(valid_rows), batch_size):
        batch = valid_rows[start:start + batch_size]
        source_embeddings = _encode(model, [row["source"] for row in batch], batch_size)
        target_embeddings = _encode(model, [row["target"] for row in batch], batch_size)
        scores.extend(paired_cosine_similarity(source_embeddings, target_embeddings))
        print(
            f"Scored {min(start + batch_size, len(valid_rows))}/{len(valid_rows)} pairs",
            flush=True,
        )

    results = [
        {
            "id": row["id"],
            "split": row.get("split"),
            "source": row["source"],
            "target": row["target"],
            "similarity": round(float(score), 6),
            "below_threshold": float(score) < threshold,
        }
        for row, score in zip(valid_rows, scores)
    ]
    return {
        "input": str(input_path),
        "model": model_name,
        "threshold": threshold,
        "pairs_scored": len(results),
        "below_threshold": sum(item["below_threshold"] for item in results),
        "mean_similarity": sum(item["similarity"] for item in results) / len(results),
        "pairs": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check semantic similarity of labeled source/target pairs."
    )
    parser.add_argument("--input", default="data/labeled/pilot.jsonl")
    parser.add_argument("--report", default="data/labeled/similarity.json")
    parser.add_argument("--model", default=DEFAULT_SIMILARITY_MODEL)
    parser.add_argument("--threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    report = check_labeled_similarity(
        args.input,
        model_name=args.model,
        threshold=args.threshold,
        batch_size=args.batch_size,
    )
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    below_threshold = [pair for pair in report["pairs"] if pair["below_threshold"]]
    if below_threshold:
        print(
            f"\nPairs below similarity threshold ({args.threshold:.2f}):",
            flush=True,
        )
        for pair in below_threshold:
            print(f"\n[{pair['id']}] similarity={pair['similarity']:.6f}", flush=True)
            print(f"Source: {pair['source']}", flush=True)
            print(f"Target: {pair['target']}", flush=True)
    else:
        print(f"\nAll pairs meet the similarity threshold ({args.threshold:.2f}).", flush=True)
    print(
        f"Similarity check complete: {report['pairs_scored']} pairs, "
        f"{report['below_threshold']} below threshold; report={report_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

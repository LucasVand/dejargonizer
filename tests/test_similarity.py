import json
import re

import torch

from dejargonizer.similarity import check_labeled_similarity, encode_full_texts


def test_similarity_rejects_empty_labeled_dataset(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text(json.dumps({"source": "a", "target": "", "issues": ["empty_target"]}) + "\n")
    try:
        check_labeled_similarity(path)
    except ValueError as error:
        assert "No labeled" in str(error)
    else:
        raise AssertionError("Expected empty labels to be rejected")


def test_similarity_validates_threshold(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text("")
    try:
        check_labeled_similarity(path, threshold=1.1)
    except ValueError as error:
        assert "threshold" in str(error)
    else:
        raise AssertionError("Expected invalid threshold to be rejected")


def test_semantic_embedding_covers_the_end_of_long_text():
    class Tokenizer:
        def __call__(self, texts, **kwargs):
            return {
                "offset_mapping": [
                    [match.span() for match in re.finditer(r"\S+", text)]
                    for text in texts
                ]
            }

        def encode(self, text, **kwargs):
            return text.split()

        def num_special_tokens_to_add(self, *, pair):
            return 2

    class Encoder:
        tokenizer = Tokenizer()
        max_seq_length = 5

        def encode(self, texts, **kwargs):
            assert texts == ["A short example", "one two three", "four five"]
            return torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    vectors = encode_full_texts(Encoder(), ["A short example", "one two three four five"])

    assert torch.allclose(vectors, torch.tensor([[1.0, 0.0], [0.6, 0.4]]))

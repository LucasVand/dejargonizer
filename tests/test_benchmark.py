from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers import BatchEncoding

from dejargonizer.benchmark import measure
from dejargonizer.benchmark_pytorch import request


def test_warmup_excluded_and_throughput_uses_total_time():
    samples = iter([
        {"latency_ms": 5000},
        dict(latency_ms=100, decoder_ms=80, decoder_steps=3, output_tokens=2,
             hit_limit=False, input_tokens=7, first_step_ms=30, encoder_ms=15),
        dict(latency_ms=300, decoder_ms=240, decoder_steps=5, output_tokens=5,
             hit_limit=True, input_tokens=7, first_step_ms=60, encoder_ms=30),
    ])
    stats = measure("CPU", 2, 1, 150, lambda: next(samples))
    assert stats["first_request_ms"] == 5000
    assert stats["p50_latency_ms"] == 200
    assert stats["p95_latency_ms"] == 290
    assert stats["requests_per_second"] == 5
    assert stats["output_tokens_per_second"] == 17.5
    assert stats["ms_per_decoder_step"] == 40
    assert stats["limit_hits"] == 1


@pytest.mark.parametrize("max_tokens, hit_limit", [(1, True), (4, False)])
def test_pytorch_greedy_metrics(max_tokens, hit_limit):
    tokenizer = MagicMock()
    tokenizer.__len__.return_value = 3
    tokenizer.return_value = BatchEncoding(dict(
        input_ids=torch.tensor([[2, 1]]), attention_mask=torch.ones(1, 2)
    ))
    model = MagicMock()
    model.config.decoder_start_token_id = 0
    model.config.eos_token_id = 1
    model.side_effect = [
        SimpleNamespace(logits=torch.tensor([[[0., 0., 1.]]]), past_key_values="cached"),
        SimpleNamespace(logits=torch.tensor([[[0., 1., 0.]]]), past_key_values="more"),
    ]
    stats = request(model, tokenizer, "test", "cpu", max_tokens)
    assert stats["hit_limit"] is hit_limit
    assert stats["output_tokens"] == 1
    assert stats["decoder_steps"] == model.call_count
    if not hit_limit:
        assert model.call_args.kwargs["past_key_values"] == "cached"
    tokenizer.decode.assert_called_once_with([2], skip_special_tokens=True)

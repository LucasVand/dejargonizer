from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from transformers import T5Config, T5ForConditionalGeneration

from dejargonizer.export_coreml import Decoder, Encoder, export
from dejargonizer.run_coreml import generate


@torch.no_grad()
@pytest.mark.parametrize("tied", [True, False])
def test_decoder_matches_unpadded_t5(tied):
    model = T5ForConditionalGeneration(T5Config(
        vocab_size=32, d_model=16, num_heads=2, d_kv=8, d_ff=32, num_layers=1,
        decoder_start_token_id=0, tie_word_embeddings=tied,
    )).eval()
    source = torch.tensor([[8, 1, 0, 0]], dtype=torch.int32)
    mask = source.ne(0).int()
    hidden = Encoder(model)(source, mask)
    ids = torch.tensor([[0, 5, 4, 0]], dtype=torch.int32)
    for index in range(3):
        actual = Decoder(model)(ids, hidden, mask, torch.tensor([index], dtype=torch.int32))
        expected = model(input_ids=source, attention_mask=mask,
                         decoder_input_ids=ids[:, :index + 1]).logits[:, -1, :]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_export_preserves_existing_directory(tmp_path):
    with pytest.raises(ValueError, match="already exists"):
        export(tmp_path, tmp_path, 8, 8)


def test_coreml_decoding_stops_at_eos():
    tokenizer = MagicMock()
    tokenizer.__len__.return_value = 4
    tokenizer.return_value = {"input_ids": np.array([[2, 1]]), "attention_mask": np.ones((1, 2))}
    encoder, decoder = MagicMock(), MagicMock()
    encoder.predict.return_value = {"hidden_states": np.ones((1, 2, 8))}
    decoder.predict.side_effect = [
        {"logits": np.array([[0, 0, 1, 0, 2]])},
        {"logits": np.array([[0, 1, 0, 0, 2]])},
    ]
    config = dict(prefix="simplify: ", source_length=2, target_length=4, start_id=0,
                  pad_id=0, eos_id=1)
    stats = {}
    generate("test", tokenizer, encoder, decoder, config, metrics=stats)
    assert stats["input_tokens"] == stats["decoder_steps"] == 2
    assert stats["output_tokens"] == 1 and not stats["hit_limit"]
    assert stats["latency_ms"] >= stats["first_step_ms"] >= stats["encoder_ms"]
    encoder.predict.assert_called_once()
    assert decoder.predict.call_count == 2
    second = decoder.predict.call_args.args[0]
    assert second["position"].tolist() == [1]
    assert second["decoder_ids"].tolist() == [[0, 2, 0, 0]]
    tokenizer.decode.assert_called_once_with([2], skip_special_tokens=True)


def test_attention_mask_remains_finite_in_half_precision():
    from dejargonizer.export_coreml import _FiniteAttentionMask

    sentinel = torch.finfo(torch.float32).min
    with _FiniteAttentionMask():
        mask = torch.tensor([0., 1.]) * sentinel
        causal = torch.full((2, 2), fill_value=sentinel)
    assert torch.isfinite(causal.half()).all()
    torch.testing.assert_close(mask.half().softmax(0).float(), torch.tensor([1., 0.]))
    assert torch.full((1,), sentinel).item() == sentinel

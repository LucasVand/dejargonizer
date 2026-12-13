from unittest.mock import Mock

import torch

from dejargonizer.inference import Dejargonizer, _process_peak_memory_mb


def test_process_peak_memory_is_non_negative():
    assert _process_peak_memory_mb() >= 0


def test_simplify_uses_training_prefix_and_512_token_limits(monkeypatch):
    tokenizer = Mock(return_value={"input_ids": torch.tensor([[1, 2]])})
    tokenizer.decode.return_value = "A simpler sentence."
    model = Mock()
    model.parameters.return_value = iter([torch.empty(0)])
    model.generate.return_value = torch.tensor([[0, 1]])
    monkeypatch.setattr("transformers.T5Tokenizer.from_pretrained", lambda _: tokenizer)
    monkeypatch.setattr("transformers.T5ForConditionalGeneration.from_pretrained", lambda _: model)
    monkeypatch.setattr("dejargonizer.inference._device_memory_metrics", lambda _: {})

    simplifier = Dejargonizer("test")
    assert simplifier.simplify("  A technical sentence.  ") == "A simpler sentence."
    tokenizer.assert_called_once_with(
        "simplify: A technical sentence.", return_tensors="pt", truncation=True, max_length=512
    )
    assert model.generate.call_args.kwargs["max_new_tokens"] == 512

    simplifier.simplify("A technical sentence.", max_input_tokens=128, max_output_tokens=64)
    assert tokenizer.call_args.kwargs["max_length"] == 128
    assert model.generate.call_args.kwargs["max_new_tokens"] == 64

    simplifier.simplify("A technical sentence.", max_output_tokens=600)
    assert model.generate.call_args.kwargs["max_new_tokens"] == 512

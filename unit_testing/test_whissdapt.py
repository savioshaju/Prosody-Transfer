"""Unit tests for the WhiSSDapt sentence stress detection implementation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from transformers import WhisperConfig, WhisperModel

ASR_ROOT = Path(__file__).resolve().parents[1] / "ASR"
if str(ASR_ROOT) not in sys.path:
    sys.path.insert(0, str(ASR_ROOT))

from whissdapt.config import FusionMode, WhiSSDaptConfig, default_temperature_for_dataset
from whissdapt.evaluate import aggregate_token_preds_to_words
from whissdapt.model import WhiSSDaptModel


def _tiny_whisper() -> WhisperModel:
    cfg = WhisperConfig(
        vocab_size=128,
        num_mel_bins=80,
        encoder_layers=12,
        encoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_layers=12,
        decoder_attention_heads=2,
        decoder_ffn_dim=64,
        d_model=32,
        max_source_positions=1500,
        max_target_positions=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        decoder_start_token_id=1,
    )
    return WhisperModel(cfg)


@pytest.mark.parametrize(
    "mode",
    ["whissdapt", "whistress", "e1_9_d9", "e3_9_d9", "e1_12_d9", "e1_9_d12", "e_weighted_d9"],
)
def test_whissdapt_forward_backward_all_fusion_modes(mode: FusionMode) -> None:
    backbone = _tiny_whisper()
    cfg = WhiSSDaptConfig(
        d_model=32,
        classifier_hidden_dim=64,
        fusion_mode=mode,
        temperature=0.1,
    )
    model = WhiSSDaptModel(cfg, backbone=backbone)

    # Backbone must remain completely frozen
    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert any(p.requires_grad for p in model.additional_decoder_block.parameters())
    assert any(p.requires_grad for p in model.classifier.parameters())

    input_features = torch.randn(2, 80, 3000)
    decoder_input_ids = torch.randint(3, 100, (2, 8))
    decoder_attention_mask = torch.ones((2, 8), dtype=torch.long)
    labels = torch.tensor(
        [
            [-100, 0, 1, 0, 1, 0, 0, -100],
            [-100, 1, 0, 0, 1, 0, -100, -100],
        ],
        dtype=torch.long,
    )

    out = model(
        input_features=input_features,
        decoder_input_ids=decoder_input_ids,
        decoder_attention_mask=decoder_attention_mask,
        labels=labels,
    )
    assert out["logits"].shape == (2, 8, 2)
    assert torch.isclose(out["alpha_enc"].sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(out["alpha_dec"].sum(), torch.tensor(1.0), atol=1e-5)

    out["loss"].backward()
    if mode == "whissdapt":
        assert model.w_enc.grad is not None
        assert model.w_dec.grad is not None
    elif mode == "e_weighted_d9":
        assert model.w_enc.grad is not None
        assert model.w_dec.grad is None


def test_word_prediction_aggregation() -> None:
    # 2 prefix tokens (-1), word 0 (2 subwords), word 1 (1 subword), word 2 (2 subwords), EOS (-1)
    word_ids = [-1, -1, 0, 0, 1, 2, 2, -1]
    token_preds = [1, 0, 0, 1, 0, 0, 0, 1]
    word_preds = aggregate_token_preds_to_words(token_preds, word_ids, num_words=3)
    assert word_preds == [1, 0, 0]


def test_default_temperature_selection() -> None:
    assert default_temperature_for_dataset("ASR/datasets/TinyStress-15K") == 0.01
    assert default_temperature_for_dataset("ASR/datasets/EmphAssess") == 0.1

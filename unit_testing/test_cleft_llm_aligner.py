"""Tests for LLMAlignerWrapper and its integration into AwesomeCleftPipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aligner.llm_aligner_wrapper import LLMAlignerWrapper
from cleft.awesome_cleft_pipeline import AwesomeAlignerWrapper, AwesomeCleftPipeline
from aligner.morpho_simalign import MorphoSimAligner
from aligner.simalign_wrapper import SimAlignerWrapper
from llm_aligner import LLMClient


class _MockClient(LLMClient):
    def __init__(self, responses: List[str], model: str = "gemini-3.5-flash-lite") -> None:
        self.model = model
        self._responses = list(responses)
        self.calls: int = 0

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        return self._responses[min(self.calls - 1, len(self._responses) - 1)]


def test_llm_aligner_wrapper_defaults_to_gemini_and_reads_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    wrapper = LLMAlignerWrapper()
    assert wrapper.provider == "gemini"
    with pytest.raises(Exception, match="Gemini API key is required"):
        wrapper._get_aligner()

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-env-key")
    wrapper2 = LLMAlignerWrapper()
    aligner = wrapper2._get_aligner()
    assert aligner.client.model == "gemini-3.5-flash-lite"


def test_llm_aligner_wrapper_standardized_output_en_to_ml_and_ml_to_en() -> None:
    # EN: Raman gave Krishnan two books yesterday .
    # ML: രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു .
    en = "Raman gave Krishnan two books yesterday."
    ml = "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു."
    mock_json = json.dumps(
        {
            "alignments": [
                {"source_indices": [0], "target_indices": [0], "alignment_type": "direct", "confidence": 0.99},
                {"source_indices": [1], "target_indices": [5], "alignment_type": "direct", "confidence": 0.96},
                {"source_indices": [2], "target_indices": [2], "alignment_type": "morphological", "confidence": 0.95},
                {"source_indices": [3, 4], "target_indices": [3, 4], "alignment_type": "many_to_many", "confidence": 0.97},
                {"source_indices": [5], "target_indices": [1], "alignment_type": "direct", "confidence": 0.98},
                {"source_indices": [6], "target_indices": [6], "alignment_type": "direct", "confidence": 1.0},
            ]
        }
    )

    wrapper = LLMAlignerWrapper(client=_MockClient([mock_json, mock_json]))

    # Forward EN -> ML
    res_fwd = wrapper.align(en, ml)
    required_keys = {
        "src_sentence",
        "tgt_sentence",
        "src_tokens",
        "tgt_tokens",
        "source_tokens",
        "target_tokens",
        "aligned_pairs",
        "reconciled_pairs",
        "src_to_tgt_alignments",
        "tgt_to_src_alignments",
        "unaligned_src",
        "unaligned_tgt",
        "alignment_map_forward",
        "alignment_map_reverse",
        "coverage",
    }
    assert required_keys.issubset(res_fwd.keys())
    assert res_fwd["alignment_map_forward"][0] == [0]
    assert res_fwd["alignment_map_forward"][3] == [3, 4]
    assert res_fwd["reconciled_pairs"][0]["confidence"] == "HIGH_BIDIRECTIONAL"

    # Reverse ML -> EN (used in post-cleft verification)
    res_rev = wrapper.align(ml, en)
    assert res_rev["src_tokens"][0] == "രാമൻ"
    assert res_rev["tgt_tokens"][0] == "Raman"
    assert res_rev["alignment_map_forward"][1] == [5]  # ഇന്നലെ -> yesterday


def test_awesome_cleft_pipeline_preserves_existing_and_supports_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    p_morpho = AwesomeCleftPipeline(aligner_type="morpho")
    assert isinstance(p_morpho.aligner, MorphoSimAligner)

    p_sim = AwesomeCleftPipeline(aligner_type="simalign")
    assert isinstance(p_sim.aligner, SimAlignerWrapper)

    p_awe = AwesomeCleftPipeline(aligner_type="awesome")
    assert isinstance(p_awe.aligner, AwesomeAlignerWrapper)

    p_llm = AwesomeCleftPipeline(aligner_type="llm", llm_provider="gemini", aligner_model="gemini-3.5-flash-lite")
    assert isinstance(p_llm.aligner, LLMAlignerWrapper)
    assert p_llm.aligner.provider == "gemini"
    assert p_llm.aligner.model_name == "gemini-3.5-flash-lite"

    # End-to-end process() with mocked GeminiClient
    mock_json = json.dumps(
        {
            "alignments": [
                {"source_indices": [0], "target_indices": [0], "alignment_type": "direct", "confidence": 0.99},
                {"source_indices": [1], "target_indices": [5], "alignment_type": "direct", "confidence": 0.96},
                {"source_indices": [2], "target_indices": [2], "alignment_type": "morphological", "confidence": 0.95},
                {"source_indices": [3, 4], "target_indices": [3, 4], "alignment_type": "many_to_many", "confidence": 0.97},
                {"source_indices": [5], "target_indices": [1], "alignment_type": "direct", "confidence": 0.98},
                {"source_indices": [6], "target_indices": [6], "alignment_type": "direct", "confidence": 1.0},
            ]
        }
    )
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("llm_aligner.client.GeminiClient.complete", lambda self, sys_p, usr_p: mock_json)

    out = p_llm.process(
        english_sentence="Raman gave Krishnan two books yesterday.",
        malayalam_sentence="രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു.",
        english_focus="Raman",
        operation="CLEFT",
    )
    assert out["focused_malayalam_constituent"] == "രാമൻ"
    assert "രാമനാണ്" in out["emphasized_malayalam_sentence"]
    assert "കൊടുത്തത്" in out["emphasized_malayalam_sentence"]

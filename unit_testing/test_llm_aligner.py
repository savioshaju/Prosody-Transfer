"""Unit tests for the standalone English-Malayalam LLM alignment pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import pytest

import main as cli_main
from llm_aligner import (
    AlignmentResult,
    AlignmentType,
    LLMAligner,
    LLMAlignmentError,
    LLMClient,
    tokenize_english,
    tokenize_malayalam,
)
from llm_aligner.validator import extract_json_object


class FakeLLMClient(LLMClient):
    """Deterministic mock LLM client returning pre-scripted responses."""

    def __init__(self, responses: List[str], model: str = "qwen3-mock") -> None:
        self.model = model
        self._responses = list(responses)
        self.prompts_seen: List[str] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts_seen.append(user_prompt)
        if not self._responses:
            raise AssertionError("No more mock responses configured.")
        return self._responses.pop(0)


def test_tokenizers_preserve_original_text_and_indices() -> None:
    en_tokens = tokenize_english("The CAT sent the book.")
    assert en_tokens == ["The", "CAT", "sent", "the", "book", "."]

    ml_tokens = tokenize_malayalam("പൂച്ചയാണ് പുസ്തകം അയച്ചത്.")
    assert ml_tokens == ["പൂച്ചയാണ്", "പുസ്തകം", "അയച്ചത്", "."]

    # Malayalam with ZWJ/ZWNJ (chillu/conjuncts)
    zwj_tokens = tokenize_malayalam("അവൻ്റെ പുസ്തകം!")
    assert zwj_tokens == ["അവൻ്റെ", "പുസ്തകം", "!"]


def test_align_cleft_example_with_think_block_and_unaligned_tokens() -> None:
    raw_response = """<think>
Analyzing SVO -> SOV reordering and cleft morphology:
- "The" [0] and "the" [3] are unaligned articles.
- "CAT" [1] -> "പൂച്ചയാണ്" [0] (morphological cleft copula -ആണ്)
- "sent" [2] -> "അയച്ചത്" [2] (morphological nominalized verb -അത്)
- "book" [4] -> "പുസ്തകം" [1] (direct)
- "." [5] -> "." [3] (direct)
</think>
```json
{
  "alignments": [
    {"source_indices": [1], "target_indices": [0], "alignment_type": "morphological", "confidence": 0.97, "rationale": "clefted subject"},
    {"source_indices": [2], "target_indices": [2], "alignment_type": "morphological", "confidence": 0.95, "rationale": "nominalized verb"},
    {"source_indices": [4], "target_indices": [1], "alignment_type": "direct", "confidence": 0.99},
    {"source_indices": [5], "target_indices": [3], "alignment_type": "direct", "confidence": 1.0}
  ],
  "unaligned_source_indices": [0, 3],
  "unaligned_target_indices": []
}
```"""
    client = FakeLLMClient([raw_response])
    aligner = LLMAligner(client=client, max_retries=3)

    result = aligner.align("The CAT sent the book.", "പൂച്ചയാണ് പുസ്തകം അയച്ചത്.")
    assert isinstance(result, AlignmentResult)
    assert result.attempts == 1
    assert result.model == "qwen3-mock"

    # Original token preservation and 0-based indexing
    assert [(t.index, t.token) for t in result.source_tokens] == [
        (0, "The"),
        (1, "CAT"),
        (2, "sent"),
        (3, "the"),
        (4, "book"),
        (5, "."),
    ]
    assert [(t.index, t.token) for t in result.target_tokens] == [
        (0, "പൂച്ചയാണ്"),
        (1, "പുസ്തകം"),
        (2, "അയച്ചത്"),
        (3, "."),
    ]

    # Alignments and types
    assert len(result.alignments) == 4
    assert result.alignments[0].source_tokens == ["CAT"]
    assert result.alignments[0].target_tokens == ["പൂച്ചയാണ്"]
    assert result.alignments[0].alignment_type == AlignmentType.MORPHOLOGICAL
    assert result.alignments[0].confidence == pytest.approx(0.97)

    # Unaligned tokens
    assert [(t.index, t.token) for t in result.unaligned_source] == [(0, "The"), (3, "the")]
    assert result.unaligned_target == []


def test_many_to_one_one_to_many_and_grammatical_alignments() -> None:
    raw_response = json.dumps(
        {
            "alignments": [
                {"source_indices": [0, 1, 2], "target_indices": [0], "alignment_type": "many_to_one", "confidence": 0.92},
                {"source_indices": [3], "target_indices": [1, 2], "alignment_type": "one_to_many", "confidence": 0.88},
                {"source_indices": [4], "target_indices": [3], "alignment_type": "grammatical", "confidence": 0.90},
            ]
        }
    )
    client = FakeLLMClient([raw_response])
    aligner = LLMAligner(client=client)

    result = aligner.align_tokens(
        source_tokens=["in", "the", "garden", "quickly", "did"],
        target_tokens=["തോട്ടത്തിൽ", "വളരെ", "വേഗത്തിൽ", "ചെയ്തു"],
    )
    assert result.alignments[0].alignment_type == AlignmentType.MANY_TO_ONE
    assert result.alignments[0].source_tokens == ["in", "the", "garden"]
    assert result.alignments[0].target_tokens == ["തോട്ടത്തിൽ"]
    assert result.alignments[1].alignment_type == AlignmentType.ONE_TO_MANY
    assert result.alignments[2].alignment_type == AlignmentType.GRAMMATICAL


def test_retry_on_malformed_json_and_out_of_bounds_index() -> None:
    bad_json = "not valid json at all"
    out_of_bounds = json.dumps(
        {
            "alignments": [
                {"source_indices": [99], "target_indices": [0], "alignment_type": "direct", "confidence": 0.9}
            ]
        }
    )
    valid_json = json.dumps(
        {
            "alignments": [
                {"source_indices": [0], "target_indices": [0], "alignment_type": "direct", "confidence": 0.95}
            ]
        }
    )

    client = FakeLLMClient([bad_json, out_of_bounds, valid_json])
    aligner = LLMAligner(client=client, max_retries=3)

    result = aligner.align("Book", "പുസ്തകം")
    assert result.attempts == 3
    assert len(client.prompts_seen) == 3
    assert "ERROR:" in client.prompts_seen[1]
    assert "out-of-bounds source index 99" in client.prompts_seen[2]
    assert len(result.metadata["retry_errors"]) == 2


def test_exhausted_retries_raises_alignment_error() -> None:
    client = FakeLLMClient(["{broken", "{still broken"])
    aligner = LLMAligner(client=client, max_retries=2)

    with pytest.raises(LLMAlignmentError) as exc_info:
        aligner.align("Book", "പുസ്തകം")
    assert len(exc_info.value.errors) == 2


def test_extract_json_handles_braces_inside_strings() -> None:
    text = 'Here is the result: {"alignments": [{"rationale": "braces {in} text"}], "x": 1} trailing'
    extracted = extract_json_object(text)
    assert json.loads(extracted) == {"alignments": [{"rationale": "braces {in} text"}], "x": 1}


def test_no_simalign_or_awesome_align_dependencies() -> None:
    forbidden = {"simalign", "awesome_align", "transformers", "torch"}
    loaded = set(sys.modules.keys())
    # Ensure importing llm_aligner and main did not pull in embedding aligners
    assert not (forbidden & loaded)


def test_cli_main_outputs_json_and_writes_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample_response = json.dumps(
        {
            "alignments": [
                {"source_indices": [1], "target_indices": [0], "alignment_type": "morphological", "confidence": 0.96},
                {"source_indices": [2], "target_indices": [2], "alignment_type": "morphological", "confidence": 0.94},
                {"source_indices": [4], "target_indices": [1], "alignment_type": "direct", "confidence": 0.99},
                {"source_indices": [5], "target_indices": [3], "alignment_type": "direct", "confidence": 1.0},
            ]
        }
    )

    monkeypatch.setattr(
        cli_main.OllamaClient,
        "complete",
        lambda self, system_prompt, user_prompt: sample_response,
    )

    out_file = tmp_path / "alignment.json"
    exit_code = cli_main.main(
        [
            "--en",
            "The CAT sent the book.",
            "--ml",
            "പൂച്ചയാണ് പുസ്തകം അയച്ചത്.",
            "--output",
            str(out_file),
        ]
    )
    assert exit_code == 0

    captured = capsys.readouterr()
    stdout_data = json.loads(captured.out)
    file_data = json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout_data == file_data
    assert stdout_data["source_tokens"][1] == {"index": 1, "token": "CAT"}
    assert [t["token"] for t in stdout_data["unaligned_source"]] == ["The", "the"]


def test_cli_openai_compatible_backend(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sample_response = json.dumps(
        {
            "alignments": [
                {"source_indices": [0], "target_indices": [0], "alignment_type": "direct", "confidence": 0.99}
            ]
        }
    )
    monkeypatch.setattr(
        cli_main.OpenAICompatibleClient,
        "complete",
        lambda self, system_prompt, user_prompt: sample_response,
    )

    exit_code = cli_main.main(
        [
            "--backend",
            "openai",
            "--base-url",
            "https://openrouter.ai/api/v1",
            "--model",
            "qwen/qwen3-8b",
            "--en",
            "Book",
            "--ml",
            "പുസ്തകം",
        ]
    )
    assert exit_code == 0
    stdout_data = json.loads(capsys.readouterr().out)
    assert stdout_data["model"] == "qwen/qwen3-8b"
    assert stdout_data["alignments"][0]["target_tokens"] == ["പുസ്തകം"]


def test_unaligned_marker_items_are_routed_to_unaligned_lists() -> None:
    raw_response = json.dumps(
        {
            "alignments": [
                {"source_indices": [0], "target_indices": [], "alignment_type": "UNALIGNED", "confidence": 0.9},
                {"source_indices": [1], "target_indices": [0], "alignment_type": "direct", "confidence": 0.99},
            ]
        }
    )
    client = FakeLLMClient([raw_response])
    aligner = LLMAligner(client=client)

    result = aligner.align("The book", "പുസ്തകം")
    assert len(result.alignments) == 1
    assert result.alignments[0].source_tokens == ["book"]
    assert [(t.index, t.token) for t in result.unaligned_source] == [(0, "The")]
    assert result.unaligned_target == []


def test_cli_gemini_backend(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sample_response = json.dumps(
        {
            "alignments": [
                {"source_indices": [0], "target_indices": [0], "alignment_type": "direct", "confidence": 0.99}
            ]
        }
    )
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(
        cli_main.GeminiClient,
        "complete",
        lambda self, system_prompt, user_prompt: sample_response,
    )

    exit_code = cli_main.main(
        [
            "--backend",
            "gemini",
            "--en",
            "Book",
            "--ml",
            "പുസ്തകം",
        ]
    )
    assert exit_code == 0
    stdout_data = json.loads(capsys.readouterr().out)
    assert stdout_data["model"] == "gemini-3.5-flash-lite"
    assert stdout_data["alignments"][0]["target_tokens"] == ["പുസ്തകം"]

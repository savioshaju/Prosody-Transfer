"""Unit tests for the standalone Malayalam prosody alignment and CSV evaluation pipeline."""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path
from typing import List

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm_aligner import LLMClient
from prosody_eval import (
    AlignmentDiskCache,
    GeminiFocusAligner,
    StandaloneProsodyPipeline,
    TokenConfusion,
    compare_malayalam_sentences,
    parse_binary_labels,
)
from prosody_eval.evaluate_csv import evaluate_csv
from prosody_eval.pipeline import resolve_base_focus_in_input


class _StubLLMClient(LLMClient):
    def __init__(self, responses: List[str], model: str = "gemini-3.5-flash-lite") -> None:
        self.model = model
        self._responses = list(responses)
        self.call_count = 0

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.call_count += 1
        resp = self._responses[min(self.call_count - 1, len(self._responses) - 1)]
        if isinstance(resp, Exception):
            raise resp
        return resp


def test_reverse_focus_aligner_and_caching(tmp_path: Path) -> None:
    cache = AlignmentDiskCache(tmp_path / "cache.jsonl")
    resp = json.dumps({"aligned_source_indices": [0, 1], "ambiguous": False, "confidence": 0.96, "rationale": "The 2015"})
    client = _StubLLMClient([resp])
    aligner = GeminiFocusAligner(client=client, cache=cache, requests_per_minute=0)

    en = "The 2015 report was published by the committee in Delhi."
    ml = "2015-ലെ റിപ്പോർട്ട് ദില്ലിയിലെ സമിതിയാണ് പ്രസിദ്ധീകരിച്ചത്."
    res1 = aligner.align_focus(en, ml, "2015-ലെ")
    assert res1.source_prosody_word == "The 2015"
    assert res1.source_prosody_labels == [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    assert len(res1.source_prosody_labels) == len(en.split())
    assert not res1.cached
    assert client.call_count == 1

    # Second call with identical inputs hits disk cache
    res2 = aligner.align_focus(en, ml, "2015-ലെ")
    assert res2.cached
    assert res2.source_prosody_word == "The 2015"
    assert client.call_count == 1


def test_reverse_focus_aligner_handles_ambiguity_and_oob_retry() -> None:
    oob = json.dumps({"aligned_source_indices": [99], "ambiguous": False, "confidence": 0.9})
    ambig = json.dumps({"aligned_source_indices": [], "ambiguous": True, "confidence": 0.2})
    client = _StubLLMClient([oob, ambig])
    aligner = GeminiFocusAligner(client=client, requests_per_minute=0)

    res = aligner.align_focus("Raman gave books.", "രാമൻ പുസ്തകം കൊടുത്തു.", "ഏതോ")
    assert res.ambiguous is True
    assert res.source_prosody_word == ""
    assert res.source_prosody_labels == [0, 0, 0]
    assert client.call_count == 2


def test_unicode_nfc_normalization_distinguishes_encoding_diffs() -> None:
    nfc = "രാമനാണ് ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തത്."
    nfd = unicodedata.normalize("NFD", nfc)
    # Construct a string with decomposed vowel sign that visually matches NFC
    if nfc == nfd:
        # Force a known NFD decomposition difference (e.g., െ + ാ vs ൊ in ഓ/കൊ)
        nfd = nfc.replace("ൊ", "\u0d46\u0d3e")

    cmp_res = compare_malayalam_sentences(nfc, nfd)
    assert cmp_res["raw_exact_match"] is False
    assert cmp_res["nfc_exact_match"] is True
    assert cmp_res["encoding_only_diff"] is True


def test_parse_labels_and_token_confusion() -> None:
    assert parse_binary_labels("[1, 1, 0, 0]") == [1, 1, 0, 0]
    assert parse_binary_labels("1 0 1") == [1, 0, 1]
    assert parse_binary_labels("[1, 2, 0]") is None
    assert parse_binary_labels("not-labels") is None

    conf = TokenConfusion()
    conf.update([1, 1, 0, 0], [1, 0, 0, 1])
    m = conf.metrics()
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5


def test_evaluate_csv_end_to_end_and_resume(tmp_path: Path) -> None:
    csv_path = tmp_path / "Synthetic_data.csv"
    df = pd.DataFrame(
        [
            {
                "Source_Sentence": "Raman gave Krishnan two books yesterday.",
                "Input_Sentence": "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു.",
                "Target_Sentence": "രാമനാണ് ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തത്.",
                "Target_Prosody_word": "രാമൻ",
                "Source_Prosody_word": "Raman",
                "Source_Prosody_labels": "[1, 0, 0, 0, 0, 0]",
            },
            {
                "Source_Sentence": "Raman gave Krishnan two books yesterday.",
                "Input_Sentence": "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു.",
                "Target_Sentence": "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തത്.",
                "Target_Prosody_word": "ഇന്നലെ",
                "Source_Prosody_word": "yesterday",
                "Source_Prosody_labels": "[0, 0, 0, 0, 0]",  # deliberate length mismatch
            },
        ]
    )
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    resp1 = json.dumps({"aligned_source_indices": [0], "ambiguous": False, "confidence": 0.99})
    resp2 = json.dumps({"aligned_source_indices": [5], "ambiguous": False, "confidence": 0.98})
    client = _StubLLMClient([resp1, resp2])
    aligner = GeminiFocusAligner(
        client=client,
        cache=AlignmentDiskCache(tmp_path / "cache.jsonl"),
        requests_per_minute=0,
    )
    pipeline = StandaloneProsodyPipeline(focus_aligner=aligner)

    out_csv = tmp_path / "preds.csv"
    report_json = tmp_path / "report.json"

    report = evaluate_csv(
        csv_path=csv_path,
        output_csv=out_csv,
        report_json=report_json,
        pipeline=pipeline,
        resume=False,
    )
    assert report["total_samples"] == 2
    assert report["succeeded_samples"] == 2
    assert report["failed_samples"] == 0
    assert report["alignment_f1"] == 1.0
    assert report["source_phrase_exact_match_accuracy"] == 1.0
    assert report["label_length_mismatch_count"] == 1
    assert report["invalid_label_count"] == 0
    assert out_csv.exists()
    assert report_json.exists()

    # Verify resume skips completed rows with 0 additional LLM calls
    calls_before = client.call_count
    report_resumed = evaluate_csv(
        csv_path=csv_path,
        output_csv=out_csv,
        report_json=report_json,
        pipeline=pipeline,
        resume=True,
    )
    assert client.call_count == calls_before
    assert report_resumed["total_samples"] == 2


def test_resolve_base_focus_and_normalized_cache_key() -> None:
    assert (
        resolve_base_focus_in_input(
            "2015 ലെ കോമൺവെൽത്ത് കരാട്ടെ ഗെയിംസ് ഇന്ത്യയിലെ ഡൽഹിയിൽ നടത്തി.",
            "ഡൽഹിയിലാണ്",
        )
        == "ഡൽഹിയിൽ"
    )
    assert (
        resolve_base_focus_in_input(
            "റോബർട്ട് ബോബി ജോർജ്ജിനെ അഞ്ജു വിവാഹം കഴിച്ചു.",
            "റോബര്\u200dട്ട് ബോബി ജോർജ്ജിനെയാണ്",
        )
        == "റോബർട്ട് ബോബി ജോർജ്ജിനെ"
    )
    k1 = AlignmentDiskCache.make_key("gemini-3.5-flash-lite", "The CAT  sent.", "പൂച്ച  അയച്ചു.", "പൂച്ചയാണ് ")
    k2 = AlignmentDiskCache.make_key("gemini-3.5-flash-lite", "The CAT sent.", "പൂച്ച അയച്ചു.", "പൂച്ചയാണ്")
    assert k1 == k2

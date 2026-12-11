"""JSON extraction, schema validation, and token-index reconciliation."""

from __future__ import annotations

import json
import re
from typing import Dict, List, Set

from pydantic import ValidationError

from .models import (
    AlignmentPair,
    AlignmentResult,
    AlignmentType,
    RawLLMAlignmentResponse,
)
from .tokenizer import build_token_items


class AlignmentValidationError(ValueError):
    """Raised when the LLM output cannot be parsed or fails structural/index validation."""


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", flags=re.DOTALL | re.IGNORECASE)

_ALIGNMENT_TYPE_ALIASES: Dict[str, AlignmentType] = {
    "direct": AlignmentType.DIRECT,
    "1-1": AlignmentType.DIRECT,
    "1_to_1": AlignmentType.DIRECT,
    "one_to_one": AlignmentType.DIRECT,
    "one-to-one": AlignmentType.DIRECT,
    "one_to_many": AlignmentType.ONE_TO_MANY,
    "one-to-many": AlignmentType.ONE_TO_MANY,
    "1-to-many": AlignmentType.ONE_TO_MANY,
    "many_to_one": AlignmentType.MANY_TO_ONE,
    "many-to-one": AlignmentType.MANY_TO_ONE,
    "many-to-1": AlignmentType.MANY_TO_ONE,
    "many_to_many": AlignmentType.MANY_TO_MANY,
    "many-to-many": AlignmentType.MANY_TO_MANY,
    "phrase": AlignmentType.MANY_TO_MANY,
    "phrasal": AlignmentType.MANY_TO_MANY,
    "morphological": AlignmentType.MORPHOLOGICAL,
    "morphology": AlignmentType.MORPHOLOGICAL,
    "grammatical": AlignmentType.GRAMMATICAL,
    "functional": AlignmentType.GRAMMATICAL,
}


def strip_thinking_blocks(raw_text: str) -> str:
    """Remove Qwen3 <think>...</think> reasoning blocks if present."""
    return _THINK_BLOCK_RE.sub("", raw_text).strip()


def extract_json_object(raw_text: str) -> str:
    """Extract the primary JSON object string from raw LLM output."""
    cleaned = strip_thinking_blocks(raw_text)
    if not cleaned:
        raise AlignmentValidationError("LLM returned empty output after stripping reasoning tags.")

    fenced_match = _FENCED_JSON_RE.search(cleaned)
    if fenced_match:
        return fenced_match.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        raise AlignmentValidationError("No JSON object ('{...}') found in LLM output.")

    depth = 0
    in_string = False
    escape_next = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if escape_next:
            escape_next = False
            continue
        if ch == "\\" and in_string:
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start : idx + 1]

    raise AlignmentValidationError("Unterminated JSON object in LLM output.")


def normalize_alignment_type(raw_type: str) -> AlignmentType:
    """Normalize an alignment type string into AlignmentType or raise AlignmentValidationError."""
    key = raw_type.strip().lower().replace(" ", "_")
    if key in _ALIGNMENT_TYPE_ALIASES:
        return _ALIGNMENT_TYPE_ALIASES[key]
    valid = ", ".join(t.value for t in AlignmentType)
    raise AlignmentValidationError(
        f"Invalid alignment_type '{raw_type}'. Must be one of: {valid}."
    )


def validate_and_build_result(
    raw_text: str,
    source_sentence: str,
    target_sentence: str,
    source_tokens: List[str],
    target_tokens: List[str],
    model: str,
    attempts: int,
) -> AlignmentResult:
    """Parse, validate, and reconcile LLM alignment JSON against original tokens."""
    json_str = extract_json_object(raw_text)

    try:
        parsed_dict = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise AlignmentValidationError(f"Malformed JSON: {exc}") from exc

    try:
        raw_response = RawLLMAlignmentResponse.model_validate(parsed_dict)
    except ValidationError as exc:
        raise AlignmentValidationError(f"JSON schema validation failed: {exc}") from exc

    src_len = len(source_tokens)
    tgt_len = len(target_tokens)

    validated_pairs: List[AlignmentPair] = []
    aligned_src_indices: Set[int] = set()
    aligned_tgt_indices: Set[int] = set()

    for item_idx, item in enumerate(raw_response.alignments):
        if item.alignment_type.strip().upper() == "UNALIGNED":
            continue

        if not item.source_indices or not item.target_indices:
            raise AlignmentValidationError(
                f"Alignment #{item_idx} must have non-empty source_indices and target_indices "
                f"(unless alignment_type is 'UNALIGNED')."
            )

        for s_idx in item.source_indices:
            if not (0 <= s_idx < src_len):
                raise AlignmentValidationError(
                    f"Alignment #{item_idx} has out-of-bounds source index {s_idx} "
                    f"(valid range: 0..{src_len - 1})."
                )
        for t_idx in item.target_indices:
            if not (0 <= t_idx < tgt_len):
                raise AlignmentValidationError(
                    f"Alignment #{item_idx} has out-of-bounds target index {t_idx} "
                    f"(valid range: 0..{tgt_len - 1})."
                )

        norm_type = normalize_alignment_type(item.alignment_type)

        # Deduplicate and sort indices, then map to exact original token strings
        sorted_src = sorted(set(item.source_indices))
        sorted_tgt = sorted(set(item.target_indices))

        pair = AlignmentPair(
            source_indices=sorted_src,
            target_indices=sorted_tgt,
            source_tokens=[source_tokens[i] for i in sorted_src],
            target_tokens=[target_tokens[i] for i in sorted_tgt],
            alignment_type=norm_type,
            confidence=round(float(item.confidence), 4),
            rationale=item.rationale.strip() if item.rationale else None,
        )
        validated_pairs.append(pair)
        aligned_src_indices.update(sorted_src)
        aligned_tgt_indices.update(sorted_tgt)

    src_token_items = build_token_items(source_tokens)
    tgt_token_items = build_token_items(target_tokens)

    unaligned_source = [item for item in src_token_items if item.index not in aligned_src_indices]
    unaligned_target = [item for item in tgt_token_items if item.index not in aligned_tgt_indices]

    return AlignmentResult(
        source_sentence=source_sentence,
        target_sentence=target_sentence,
        source_tokens=src_token_items,
        target_tokens=tgt_token_items,
        alignments=validated_pairs,
        unaligned_source=unaligned_source,
        unaligned_target=unaligned_target,
        model=model,
        attempts=attempts,
        metadata={
            "aligned_source_count": len(aligned_src_indices),
            "aligned_target_count": len(aligned_tgt_indices),
            "unaligned_source_count": len(unaligned_source),
            "unaligned_target_count": len(unaligned_target),
        },
    )

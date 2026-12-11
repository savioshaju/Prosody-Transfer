"""Pydantic schemas for the English-Malayalam LLM word and phrase alignment pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class AlignmentType(str, Enum):
    """Supported linguistic alignment categories between English and Malayalam."""

    DIRECT = "direct"
    ONE_TO_MANY = "one_to_many"
    MANY_TO_ONE = "many_to_one"
    MANY_TO_MANY = "many_to_many"
    MORPHOLOGICAL = "morphological"
    GRAMMATICAL = "grammatical"


class TokenItem(BaseModel):
    """A single token with its preserved original surface text and 0-based index."""

    index: int = Field(..., ge=0, description="Zero-based token index in the sentence.")
    token: str = Field(..., min_length=1, description="Original token surface text.")


class AlignmentPair(BaseModel):
    """A validated alignment link between one or more source and target tokens."""

    source_indices: List[int] = Field(
        ..., min_length=1, description="Zero-based indices of aligned English tokens."
    )
    target_indices: List[int] = Field(
        ..., min_length=1, description="Zero-based indices of aligned Malayalam tokens."
    )
    source_tokens: List[str] = Field(
        default_factory=list, description="Original English token strings."
    )
    target_tokens: List[str] = Field(
        default_factory=list, description="Original Malayalam token strings."
    )
    alignment_type: AlignmentType = Field(
        ..., description="Linguistic category of this alignment."
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Estimated alignment confidence in [0.0, 1.0]."
    )
    rationale: Optional[str] = Field(
        default=None, description="Optional brief linguistic explanation."
    )

    @field_validator("source_indices", "target_indices")
    @classmethod
    def _validate_non_negative_indices(cls, values: List[int]) -> List[int]:
        if any(idx < 0 for idx in values):
            raise ValueError("Token indices must be non-negative integers.")
        # Deduplicate while preserving ascending order for canonical output
        return sorted(set(values))


class AlignmentResult(BaseModel):
    """Complete structured JSON output returned by the LLM alignment pipeline."""

    source_sentence: str
    target_sentence: str
    source_tokens: List[TokenItem]
    target_tokens: List[TokenItem]
    alignments: List[AlignmentPair]
    unaligned_source: List[TokenItem]
    unaligned_target: List[TokenItem]
    model: str
    attempts: int = Field(..., ge=1)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RawLLMAlignmentItem(BaseModel):
    """Raw alignment item expected from the LLM before ground-truth token reconciliation."""

    source_indices: List[int] = Field(default_factory=list)
    target_indices: List[int] = Field(default_factory=list)
    alignment_type: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: Optional[str] = None


class RawLLMAlignmentResponse(BaseModel):
    """Raw JSON payload expected from the LLM."""

    alignments: List[RawLLMAlignmentItem] = Field(default_factory=list)

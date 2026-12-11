"""Gemini-first reverse prosody focus aligner (Malayalam Target_Prosody_word -> English tokens)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError

from aligner.alignment_utils import strip_punctuation
from llm_aligner import GeminiClient, LLMClient, LLMClientError, OllamaClient, OpenAICompatibleClient
from llm_aligner.validator import extract_json_object

from .cache import AlignmentDiskCache, RateLimiter, RetryStats, call_with_backoff

_REVERSE_FOCUS_SYSTEM_PROMPT = """You align a Malayalam prosodic focus phrase to its corresponding English expression in a parallel English-Malayalam sentence pair.

Malayalam Linguistic Rules:
- Malayalam is SOV with discourse scrambling, agglutinative case suffixes (-ക്ക്/-ന്, -ഇൽ, -എ, -ആൽ, -ഉടെ/-ന്റെ, -ഓട്), postpositions, cleft -ആണ്, and nominalizer -അത്.
- Strip cleft copula suffixes (-ആണ്/-യാണ്/-വാണ്/-നാണ്/-ലാണ്/-ത്താണ്) mentally when matching Target_Prosody_word to its English meaning.
- Match the EXACT semantic scope of Target_Prosody_word:
  * Include all tokens of multi-token names/acronyms (e.g., "A. T. I" for "എ. ടി. ഐയാണ്") and predicate complements ("were poor" for "മോശമാണെന്നാണ്").
  * Include a leading preposition ("in", "by", "from", "to", "for") ONLY when Target_Prosody_word carries that case/postposition AND it is not a separate matrix marker; do NOT include discourse connectives ("so", "but"), reporting clauses ("he said that"), or unaligned relative clauses.
- NEVER translate from scratch or invent words not present in the English tokens.
- NEVER guess if the correspondence is genuinely ambiguous or unsupported: set "ambiguous": true and "aligned_source_indices": [].

Return ONLY valid JSON:
{"aligned_source_indices":[int,...],"ambiguous":bool,"confidence":0.0-1.0,"rationale":"brief"}"""


class _RawReverseFocusResponse(BaseModel):
    aligned_source_indices: List[int] = Field(default_factory=list)
    ambiguous: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    rationale: Optional[str] = None


@dataclass
class ReverseFocusAlignment:
    """Structured result of aligning Malayalam Target_Prosody_word back to English tokens."""

    source_prosody_word: str
    source_prosody_labels: List[int]
    english_tokens: List[str]
    aligned_indices: List[int]
    ambiguous: bool
    confidence: float
    rationale: str
    cached: bool = False
    attempts: int = 1
    error: Optional[str] = None


def tokenize_source_sentence(sentence: str) -> List[str]:
    """Whitespace tokenization matching AwesomeCleftPipeline.english_prosody_label_sequence."""
    return [tok for tok in (sentence or "").strip().split() if tok]


def build_llm_client(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = 60.0,
) -> LLMClient:
    """Create configurable LLM client (Gemini default, API key from environment variables)."""
    resolved_provider = (provider or os.environ.get("LLM_PROVIDER") or "gemini").strip().lower()
    resolved_model = model or os.environ.get("LLM_MODEL") or None

    if resolved_provider == "gemini":
        return GeminiClient(model=resolved_model, base_url=base_url, timeout=timeout)
    if resolved_provider == "ollama":
        return OllamaClient(model=resolved_model, base_url=base_url, timeout=timeout)
    if resolved_provider in ("openai", "openai_compatible"):
        return OpenAICompatibleClient(model=resolved_model, base_url=base_url, timeout=timeout)
    raise ValueError(f"Unsupported LLM provider '{resolved_provider}'.")


class GeminiFocusAligner:
    """Aligns Malayalam Target_Prosody_word to English tokens with validation, caching, and rate limiting."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        requests_per_minute: float = 12.0,
        max_retries: int = 4,
        cache: Optional[AlignmentDiskCache] = None,
        client: Optional[LLMClient] = None,
    ) -> None:
        self.provider = (provider or os.environ.get("LLM_PROVIDER") or "gemini").strip().lower()
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.rate_limiter = RateLimiter(requests_per_minute=requests_per_minute)
        self.cache = cache
        self.stats = RetryStats()
        self._client = client

    def _get_client(self) -> LLMClient:
        if self._client is None:
            self._client = build_llm_client(
                provider=self.provider,
                model=self.model,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    def align_focus(
        self,
        source_sentence: str,
        input_sentence: str,
        target_prosody_word: str,
    ) -> ReverseFocusAlignment:
        """Align Malayalam Target_Prosody_word to English tokens in Source_Sentence."""
        en_tokens = tokenize_source_sentence(source_sentence)
        if not en_tokens or not target_prosody_word.strip():
            return ReverseFocusAlignment(
                source_prosody_word="",
                source_prosody_labels=[0] * len(en_tokens),
                english_tokens=en_tokens,
                aligned_indices=[],
                ambiguous=True,
                confidence=0.0,
                rationale="Empty source sentence or target prosody word.",
                error="EMPTY_INPUT",
            )

        client = self._get_client()
        model_name = getattr(client, "model", self.model or "gemini-3.5-flash-lite")

        cache_key = None
        if self.cache is not None:
            cache_key = AlignmentDiskCache.make_key(
                model_name, source_sentence, input_sentence, target_prosody_word
            )
            cached = self.cache.get(cache_key)
            if cached is not None:
                self.stats.cache_hits += 1
                indices = [i for i in cached.get("aligned_indices", []) if 0 <= i < len(en_tokens)]
                return self._build_alignment_from_indices(
                    en_tokens=en_tokens,
                    indices=indices,
                    ambiguous=bool(cached.get("ambiguous", False)),
                    confidence=float(cached.get("confidence", 0.0)),
                    rationale=str(cached.get("rationale", "")),
                    cached=True,
                    attempts=0,
                )

        indexed_en = " ".join(f"{i}:{tok}" for i, tok in enumerate(en_tokens))
        base_prompt = (
            f"EN ({len(en_tokens)} tokens, 0..{len(en_tokens) - 1}): {indexed_en}\n"
            f"ML sentence: {input_sentence.strip()}\n"
            f"ML Target_Prosody_word: {target_prosody_word.strip()}\n"
            f"Return ONLY the JSON object."
        )

        prompt = base_prompt
        total_attempts = 0
        last_err = ""

        for parse_try in range(2):
            try:
                raw_text, api_attempts = call_with_backoff(
                    lambda p=prompt: client.complete(_REVERSE_FOCUS_SYSTEM_PROMPT, p),
                    rate_limiter=self.rate_limiter,
                    max_retries=self.max_retries,
                    stats=self.stats,
                )
                total_attempts += api_attempts
            except (LLMClientError, Exception) as exc:
                return ReverseFocusAlignment(
                    source_prosody_word="",
                    source_prosody_labels=[0] * len(en_tokens),
                    english_tokens=en_tokens,
                    aligned_indices=[],
                    ambiguous=True,
                    confidence=0.0,
                    rationale="",
                    attempts=total_attempts + 1,
                    error=f"API_ERROR: {exc}",
                )

            try:
                json_str = extract_json_object(raw_text)
                parsed = _RawReverseFocusResponse.model_validate(json.loads(json_str))
                for idx in parsed.aligned_source_indices:
                    if not (0 <= idx < len(en_tokens)):
                        raise ValueError(f"Index {idx} out of bounds 0..{len(en_tokens) - 1}")
                clean_indices = sorted(set(parsed.aligned_source_indices))
                if self.cache is not None and cache_key is not None:
                    self.cache.set(
                        cache_key,
                        {
                            "aligned_indices": clean_indices,
                            "ambiguous": parsed.ambiguous,
                            "confidence": parsed.confidence,
                            "rationale": parsed.rationale or "",
                        },
                    )
                return self._build_alignment_from_indices(
                    en_tokens=en_tokens,
                    indices=clean_indices,
                    ambiguous=parsed.ambiguous,
                    confidence=parsed.confidence,
                    rationale=parsed.rationale or "",
                    cached=False,
                    attempts=total_attempts,
                )
            except (ValueError, ValidationError, json.JSONDecodeError) as exc:
                last_err = str(exc)
                if parse_try == 0:
                    prompt = (
                        f"{base_prompt}\n\nERROR: {last_err}\n"
                        f"Fix and return ONLY valid JSON with indices in 0..{len(en_tokens) - 1}."
                    )

        return ReverseFocusAlignment(
            source_prosody_word="",
            source_prosody_labels=[0] * len(en_tokens),
            english_tokens=en_tokens,
            aligned_indices=[],
            ambiguous=True,
            confidence=0.0,
            rationale="",
            attempts=total_attempts,
            error=f"VALIDATION_ERROR: {last_err}",
        )

    @staticmethod
    def _build_alignment_from_indices(
        en_tokens: List[str],
        indices: List[int],
        ambiguous: bool,
        confidence: float,
        rationale: str,
        cached: bool,
        attempts: int,
    ) -> ReverseFocusAlignment:
        """Reconstruct Source_Prosody_word strictly from en_tokens (anti-hallucination)."""
        if ambiguous or not indices:
            return ReverseFocusAlignment(
                source_prosody_word="",
                source_prosody_labels=[0] * len(en_tokens),
                english_tokens=en_tokens,
                aligned_indices=[],
                ambiguous=True,
                confidence=confidence,
                rationale=rationale,
                cached=cached,
                attempts=attempts,
            )

        labels = [1 if i in set(indices) else 0 for i in range(len(en_tokens))]
        phrase_tokens = [en_tokens[i] for i in indices]
        # Strip trailing sentence-end punctuation if a single trailing token has it attached
        raw_phrase = " ".join(phrase_tokens)
        cleaned_phrase = re.sub(r"[.,!?;:]+$", "", raw_phrase).strip()
        if not cleaned_phrase:
            cleaned_phrase = strip_punctuation(raw_phrase).strip()

        return ReverseFocusAlignment(
            source_prosody_word=cleaned_phrase,
            source_prosody_labels=labels,
            english_tokens=en_tokens,
            aligned_indices=indices,
            ambiguous=False,
            confidence=confidence,
            rationale=rationale,
            cached=cached,
            attempts=attempts,
        )

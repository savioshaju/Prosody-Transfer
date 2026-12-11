"""Main orchestration pipeline for LLM-based English-Malayalam word and phrase alignment."""

from __future__ import annotations

from typing import List, Optional

from .client import LLMClient, LLMClientError, OllamaClient
from .models import AlignmentResult
from .prompts import SYSTEM_PROMPT, build_alignment_prompt, build_retry_prompt
from .tokenizer import tokenize_english, tokenize_malayalam
from .validator import AlignmentValidationError, validate_and_build_result


class LLMAlignmentError(RuntimeError):
    """Raised when alignment fails after exhausting all configured retry attempts."""

    def __init__(self, message: str, errors: Optional[List[str]] = None) -> None:
        super().__init__(message)
        self.errors = errors or []


class LLMAligner:
    """Standalone English-Malayalam word and phrase aligner powered by an LLM."""

    def __init__(
        self,
        client: Optional[LLMClient] = None,
        max_retries: int = 3,
    ) -> None:
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1.")
        self.client: LLMClient = client or OllamaClient()
        self.max_retries = max_retries

    def align(self, source_sentence: str, target_sentence: str) -> AlignmentResult:
        """Tokenize and align an English sentence and its Malayalam translation."""
        if not source_sentence or not source_sentence.strip():
            raise ValueError("English source sentence must not be empty.")
        if not target_sentence or not target_sentence.strip():
            raise ValueError("Malayalam target sentence must not be empty.")

        source_tokens = tokenize_english(source_sentence)
        target_tokens = tokenize_malayalam(target_sentence)

        if not source_tokens:
            raise ValueError("English source sentence produced zero tokens.")
        if not target_tokens:
            raise ValueError("Malayalam target sentence produced zero tokens.")

        return self.align_tokens(
            source_tokens=source_tokens,
            target_tokens=target_tokens,
            source_sentence=source_sentence,
            target_sentence=target_sentence,
        )

    def align_tokens(
        self,
        source_tokens: List[str],
        target_tokens: List[str],
        source_sentence: Optional[str] = None,
        target_sentence: Optional[str] = None,
    ) -> AlignmentResult:
        """Align pre-tokenized English and Malayalam token lists with JSON validation and retries."""
        if not source_tokens:
            raise ValueError("source_tokens must not be empty.")
        if not target_tokens:
            raise ValueError("target_tokens must not be empty.")

        src_text = source_sentence if source_sentence is not None else " ".join(source_tokens)
        tgt_text = target_sentence if target_sentence is not None else " ".join(target_tokens)

        base_prompt = build_alignment_prompt(
            source_sentence=src_text,
            target_sentence=tgt_text,
            source_tokens=source_tokens,
            target_tokens=target_tokens,
        )

        current_prompt = base_prompt
        attempt_errors: List[str] = []

        for attempt in range(1, self.max_retries + 1):
            try:
                raw_output = self.client.complete(SYSTEM_PROMPT, current_prompt)
            except LLMClientError as exc:
                err_msg = f"Attempt {attempt} client error: {exc}"
                attempt_errors.append(err_msg)
                if attempt == self.max_retries:
                    raise LLMAlignmentError(
                        f"Alignment failed after {self.max_retries} attempts: {err_msg}",
                        errors=attempt_errors,
                    ) from exc
                continue

            try:
                result = validate_and_build_result(
                    raw_text=raw_output,
                    source_sentence=src_text,
                    target_sentence=tgt_text,
                    source_tokens=source_tokens,
                    target_tokens=target_tokens,
                    model=getattr(self.client, "model", "unknown"),
                    attempts=attempt,
                )
                if attempt_errors:
                    result.metadata["retry_errors"] = attempt_errors
                return result
            except AlignmentValidationError as exc:
                err_msg = f"Attempt {attempt} validation error: {exc}"
                attempt_errors.append(err_msg)
                if attempt == self.max_retries:
                    raise LLMAlignmentError(
                        f"Alignment failed validation after {self.max_retries} attempts: {err_msg}",
                        errors=attempt_errors,
                    ) from exc
                current_prompt = build_retry_prompt(
                    original_prompt=base_prompt,
                    previous_output=raw_output,
                    error_message=str(exc),
                )

        raise LLMAlignmentError(
            f"Alignment failed after {self.max_retries} attempts.",
            errors=attempt_errors,
        )

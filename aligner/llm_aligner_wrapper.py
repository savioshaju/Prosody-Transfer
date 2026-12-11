"""LLM-based word/phrase aligner wrapper for the cleft pipeline (Gemini default, configurable provider)."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from aligner.alignment_utils import strip_punctuation
from llm_aligner import (
    GeminiClient,
    LLMAligner,
    LLMClient,
    OllamaClient,
    OpenAICompatibleClient,
    tokenize_english,
    tokenize_malayalam,
)

_MALAYALAM_CHAR_RE = re.compile(r"[\u0D00-\u0D7F]")


def _contains_malayalam(text: str) -> bool:
    return bool(_MALAYALAM_CHAR_RE.search(text or ""))


def _create_llm_client(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
) -> LLMClient:
    """Instantiate the configured LLMClient (defaults to Gemini via env vars)."""
    resolved_provider = (provider or os.environ.get("LLM_PROVIDER") or "gemini").strip().lower()
    resolved_model = model_name or os.environ.get("LLM_MODEL") or None

    if resolved_provider == "gemini":
        return GeminiClient(model=resolved_model, base_url=base_url)
    if resolved_provider == "ollama":
        return OllamaClient(model=resolved_model, base_url=base_url)
    if resolved_provider in ("openai", "openai_compatible"):
        return OpenAICompatibleClient(model=resolved_model, base_url=base_url)

    raise ValueError(
        f"Unsupported LLM provider '{resolved_provider}'. Choose from: gemini, ollama, openai."
    )


class LLMAlignerWrapper:
    """Adapter exposing llm_aligner with the standardized aligner.align() output schema."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
        client: Optional[LLMClient] = None,
    ) -> None:
        self.provider = (provider or os.environ.get("LLM_PROVIDER") or "gemini").strip().lower()
        self.model_name = model_name
        self.base_url = base_url
        self.max_retries = max_retries
        self._client: Optional[LLMClient] = client
        self._aligner: Optional[LLMAligner] = (
            LLMAligner(client=client, max_retries=max_retries) if client is not None else None
        )

    def _get_aligner(self) -> LLMAligner:
        if self._aligner is None:
            self._client = _create_llm_client(
                provider=self.provider,
                model_name=self.model_name,
                base_url=self.base_url,
            )
            self._aligner = LLMAligner(client=self._client, max_retries=self.max_retries)
        return self._aligner

    def align(self, src_sentence: str, tgt_sentence: str) -> Dict[str, Any]:
        """Align src_sentence and tgt_sentence and return the standardized alignment dict."""
        src_is_ml = _contains_malayalam(src_sentence) and not _contains_malayalam(tgt_sentence)

        if src_is_ml:
            sent_src = tokenize_malayalam(src_sentence)
            sent_tgt = tokenize_english(tgt_sentence)
            en_sent, ml_sent = tgt_sentence, src_sentence
            en_tokens, ml_tokens = sent_tgt, sent_src
        else:
            sent_src = tokenize_english(src_sentence)
            sent_tgt = tokenize_malayalam(tgt_sentence)
            en_sent, ml_sent = src_sentence, tgt_sentence
            en_tokens, ml_tokens = sent_src, sent_tgt

        if not sent_src or not sent_tgt:
            return self._build_output(src_sentence, tgt_sentence, sent_src, sent_tgt, [], [])

        aligner = self._get_aligner()
        llm_result = aligner.align_tokens(
            source_tokens=en_tokens,
            target_tokens=ml_tokens,
            source_sentence=en_sent,
            target_sentence=ml_sent,
        )

        # Expand word/phrase alignments into standardized pairwise links
        seen_links: Dict[Tuple[int, int], Dict[str, Any]] = {}
        for pair in llm_result.alignments:
            for en_idx in pair.source_indices:
                for ml_idx in pair.target_indices:
                    s_i, t_j = (ml_idx, en_idx) if src_is_ml else (en_idx, ml_idx)
                    if not (0 <= s_i < len(sent_src) and 0 <= t_j < len(sent_tgt)):
                        continue

                    src_w = sent_src[s_i]
                    tgt_w = sent_tgt[t_j]
                    is_pure_punct = (not strip_punctuation(src_w).strip()) and (
                        not strip_punctuation(tgt_w).strip()
                    )
                    if is_pure_punct:
                        conf_label = "STRUCTURAL"
                    elif pair.confidence >= 0.85:
                        conf_label = "HIGH_BIDIRECTIONAL"
                    else:
                        conf_label = "HIGH"

                    key = (s_i, t_j)
                    existing = seen_links.get(key)
                    if existing is None or pair.confidence > existing["llm_confidence"]:
                        seen_links[key] = {
                            "src_index": s_i,
                            "src_word": src_w,
                            "tgt_index": t_j,
                            "tgt_word": tgt_w,
                            "is_lexical": not is_pure_punct,
                            "is_bidirectional": not is_pure_punct and pair.confidence >= 0.85,
                            "is_punctuation_only": is_pure_punct,
                            "confidence": conf_label,
                            "llm_confidence": pair.confidence,
                            "alignment_type": pair.alignment_type.value,
                        }

        reconciled_pairs = [seen_links[k] for k in sorted(seen_links)]
        llm_alignments = [pair.model_dump() for pair in llm_result.alignments]
        return self._build_output(
            src_sentence=src_sentence,
            tgt_sentence=tgt_sentence,
            sent_src=sent_src,
            sent_tgt=sent_tgt,
            reconciled_pairs=reconciled_pairs,
            llm_alignments=llm_alignments,
        )

    @staticmethod
    def _build_output(
        src_sentence: str,
        tgt_sentence: str,
        sent_src: List[str],
        sent_tgt: List[str],
        reconciled_pairs: List[Dict[str, Any]],
        llm_alignments: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        aligned_src_indices = {p["src_index"] for p in reconciled_pairs}
        aligned_tgt_indices = {p["tgt_index"] for p in reconciled_pairs}

        unaligned_src = [
            {"index": i, "word": w}
            for i, w in enumerate(sent_src)
            if i not in aligned_src_indices
        ]
        unaligned_tgt = [
            {"index": j, "word": w}
            for j, w in enumerate(sent_tgt)
            if j not in aligned_tgt_indices
        ]

        alignment_map_forward: Dict[int, List[int]] = {}
        alignment_map_reverse: Dict[int, List[int]] = {}
        for p in reconciled_pairs:
            alignment_map_forward.setdefault(p["src_index"], []).append(p["tgt_index"])
            alignment_map_reverse.setdefault(p["tgt_index"], []).append(p["src_index"])

        src_lexical_count = sum(1 for w in sent_src if strip_punctuation(w).strip())
        aligned_src_lexical = sum(1 for p in reconciled_pairs if p["is_lexical"])
        coverage = aligned_src_lexical / max(src_lexical_count, 1)

        aligned_pairs = [(p["src_word"], p["tgt_word"]) for p in reconciled_pairs]
        tgt_to_src = [
            {
                "tgt_index": p["tgt_index"],
                "tgt_word": p["tgt_word"],
                "src_index": p["src_index"],
                "src_word": p["src_word"],
                "is_lexical": p["is_lexical"],
                "is_punctuation_only": p["is_punctuation_only"],
                "confidence": p["confidence"],
            }
            for p in reconciled_pairs
        ]

        return {
            "src_sentence": src_sentence,
            "tgt_sentence": tgt_sentence,
            "src_tokens": sent_src,
            "tgt_tokens": sent_tgt,
            "source_tokens": sent_src,
            "target_tokens": sent_tgt,
            "aligned_pairs": aligned_pairs,
            "reconciled_pairs": reconciled_pairs,
            "src_to_tgt_alignments": reconciled_pairs,
            "tgt_to_src_alignments": tgt_to_src,
            "unaligned_src": unaligned_src,
            "unaligned_tgt": unaligned_tgt,
            "alignment_map_forward": alignment_map_forward,
            "alignment_map_reverse": alignment_map_reverse,
            "coverage": coverage,
            "llm_alignments": llm_alignments,
        }

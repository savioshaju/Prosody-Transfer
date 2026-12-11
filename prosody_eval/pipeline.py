"""Standalone English-Malayalam prosody alignment and cleft transformation pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
import unicodedata
from typing import Any, Dict, List, Optional

from aligner.alignment_utils import strip_punctuation
from cleft.awesome_cleft_pipeline import AwesomeCleftPipeline

from .cache import AlignmentDiskCache
from .focus_aligner import GeminiFocusAligner, ReverseFocusAlignment


_CLEFT_SUFFIX_REWRITES = (
    ("ിലെയാണ്", "ിൽ"),
    ("ിലെയാണ്", "ിലെ"),
    ("ലെയാണ്", "ലെ"),
    ("ലെയാണ്", "ൽ"),
    ("ത്താണ്", "ത്ത്"),
    ("ത്താണ്", "ം"),
    ("വാണ്", ""),
    ("യാണ്", ""),
    ("നാണ്", "ൻ"),
    ("ലാണ്", "ൽ"),
    ("ലാണ്", "ല"),
    ("ണാണ്", "ൺ"),
    ("രാണ്", "ർ"),
    ("മാണ്", "ം"),
    ("ാണ്", ""),
    ("ആണ്", ""),
    ("ആണു്", ""),
)


def _norm_ml_token(tok: str) -> str:
    """Normalize Malayalam token for matching (NFC, atomic chillus, strip ZWNJ/ZWJ & trailing punct)."""
    t = unicodedata.normalize("NFC", strip_punctuation(tok).strip())
    t = t.replace("\u0d28\u0d4d\u200d\u0d31", "\u0d28\u0d4d\u0d31")  # ന്റ
    for seq, chillu in (
        ("\u0d30\u0d4d\u200d", "\u0d7c"),  # ര് + ZWJ -> ർ
        ("\u0d28\u0d4d\u200d", "\u0d7b"),  # ന് + ZWJ -> ൻ
        ("\u0d32\u0d4d\u200d", "\u0d7d"),  # ല് + ZWJ -> ൽ
        ("\u0d33\u0d4d\u200d", "\u0d7e"),  # ള് + ZWJ -> ൾ
        ("\u0d23\u0d4d\u200d", "\u0d7a"),  # ണ് + ZWJ -> ൺ
    ):
        t = t.replace(seq, chillu)
    return t.replace("\u200c", "").replace("\u200d", "")


def _clean_outer_span(tokens: List[str]) -> str:
    """Join matched tokens from Input_Sentence while preserving internal punctuation."""
    if not tokens:
        return ""
    joined = " ".join(tokens).strip()
    return joined.strip(".,!?;:\"'“”‘’")


def _candidate_base_stems(last_tok: str) -> List[str]:
    """Generate candidate un-clefted stems by stripping cleft copula suffixes."""
    cands = [last_tok]
    for sfx, repl in _CLEFT_SUFFIX_REWRITES:
        if last_tok.endswith(sfx) and len(last_tok) > len(sfx):
            cand = last_tok[: -len(sfx)] + repl
            if cand not in cands:
                cands.append(cand)
        if sfx in ("ാണ്", "യാണ്", "വാണ്", "ലാണ്") and last_tok.endswith(sfx) and len(last_tok) > len(sfx):
            stem = last_tok[: -len(sfx)]
            for extra in (stem + "്", stem + "ം", stem + "െ", stem + "ു", stem + "ിൽ"):
                if extra not in cands:
                    cands.append(extra)
    return cands


def resolve_base_focus_in_input(input_sentence: str, target_prosody_word: str) -> str:
    """Resolve a possibly clefted Target_Prosody_word (e.g., ഡൽഹിയിലാണ്) to its span in Input_Sentence."""
    raw_in = (input_sentence or "").strip()
    raw_tpw = " ".join((target_prosody_word or "").split())
    if not raw_in or not raw_tpw:
        return raw_tpw
    if raw_tpw in raw_in:
        return raw_tpw

    in_tokens = raw_in.split()
    in_norm = [_norm_ml_token(t) for t in in_tokens]
    tpw_tokens = raw_tpw.split()
    tpw_norm = [_norm_ml_token(t) for t in tpw_tokens]
    if not tpw_norm:
        return raw_tpw

    last_tok = tpw_norm[-1]
    last_candidates = _candidate_base_stems(last_tok)

    n = len(tpw_norm)
    for last_cand in last_candidates:
        cand_seq = tpw_norm[:-1] + [last_cand]
        for i in range(len(in_norm) - n + 1):
            if in_norm[i : i + n] == cand_seq:
                return _clean_outer_span(in_tokens[i : i + n])

    # Handle split-space vs fused tokens (e.g. '1895 ലാണ്' -> '1895ൽ')
    if n >= 2:
        fused_tpw = "".join(tpw_norm)
        for fused_cand in _candidate_base_stems(fused_tpw):
            for i, tok_norm in enumerate(in_norm):
                if tok_norm == fused_cand:
                    return _clean_outer_span([in_tokens[i]])

    # Fallback: match by prefix on last token when exact stem rewrite differs slightly
    if len(last_tok) >= 4:
        for i in range(len(in_norm) - n + 1):
            if in_norm[i : i + n - 1] == tpw_norm[:-1] and in_norm[i + n - 1].startswith(last_tok[: max(3, len(last_tok) - 4)]):
                return _clean_outer_span(in_tokens[i : i + n])

    return raw_tpw


class _NoOpAligner:
    """Lightweight placeholder when Target_Prosody_word is already supplied for clefting."""

    def align(self, src_sentence: str, tgt_sentence: str) -> Dict[str, Any]:
        src_toks = src_sentence.split()
        tgt_toks = tgt_sentence.split()
        return {
            "src_sentence": src_sentence,
            "tgt_sentence": tgt_sentence,
            "src_tokens": src_toks,
            "tgt_tokens": tgt_toks,
            "source_tokens": src_toks,
            "target_tokens": tgt_toks,
            "aligned_pairs": [],
            "reconciled_pairs": [],
            "src_to_tgt_alignments": [],
            "tgt_to_src_alignments": [],
        }


@dataclass
class ProsodyPipelineResult:
    """Structured output suitable for single-item inspection or CSV evaluation."""

    source_sentence: str
    input_sentence: str
    target_prosody_word: str
    source_prosody_word: str
    source_prosody_labels: List[int]
    target_sentence: str
    cleft_status: str
    ambiguous: bool
    confidence: float
    rationale: str
    cached: bool
    attempts: int
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StandaloneProsodyPipeline:
    """Combines Gemini reverse focus alignment with the existing cleft transformation pipeline."""

    def __init__(
        self,
        focus_aligner: Optional[GeminiFocusAligner] = None,
        cleft_pipeline: Optional[AwesomeCleftPipeline] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        requests_per_minute: float = 12.0,
        cache_path: Optional[str] = None,
    ) -> None:
        cache = AlignmentDiskCache(cache_path) if cache_path else None
        self.focus_aligner = focus_aligner or GeminiFocusAligner(
            provider=provider,
            model=model,
            requests_per_minute=requests_per_minute,
            cache=cache,
        )
        if cleft_pipeline is not None:
            self.cleft_pipeline = cleft_pipeline
        else:
            cp = AwesomeCleftPipeline(aligner_type="syntactic")
            # Avoid redundant SimAlign/API calls since malayalam_focus is explicitly supplied
            cp.aligner = _NoOpAligner()
            self.cleft_pipeline = cp

    def run(
        self,
        source_sentence: str,
        input_sentence: str,
        target_prosody_word: str,
    ) -> ProsodyPipelineResult:
        """Align Target_Prosody_word to English and generate clefted Target_Sentence."""
        align_res: ReverseFocusAlignment = self.focus_aligner.align_focus(
            source_sentence=source_sentence,
            input_sentence=input_sentence,
            target_prosody_word=target_prosody_word,
        )

        # Resolve clefted Target_Prosody_word (if any) back to its base span in Input_Sentence
        resolved_ml_focus = resolve_base_focus_in_input(input_sentence, target_prosody_word)

        # Reuse existing cleft transformation pipeline unchanged
        cleft_out = self.cleft_pipeline.process(
            english_sentence=source_sentence,
            malayalam_sentence=input_sentence,
            english_focus=align_res.source_prosody_word or "",
            malayalam_focus=resolved_ml_focus,
            operation="CLEFT",
        )
        target_sentence = cleft_out.get("emphasized_malayalam_sentence", input_sentence)
        cleft_dict = cleft_out.get("cleft_pipeline_output") or {}
        cleft_status = str(cleft_dict.get("status", "UNKNOWN"))

        return ProsodyPipelineResult(
            source_sentence=source_sentence,
            input_sentence=input_sentence,
            target_prosody_word=target_prosody_word,
            source_prosody_word=align_res.source_prosody_word,
            source_prosody_labels=align_res.source_prosody_labels,
            target_sentence=target_sentence,
            cleft_status=cleft_status,
            ambiguous=align_res.ambiguous,
            confidence=align_res.confidence,
            rationale=align_res.rationale,
            cached=align_res.cached,
            attempts=align_res.attempts,
            error=align_res.error,
        )

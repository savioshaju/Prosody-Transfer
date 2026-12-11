"""Deterministic tokenizers for English and Malayalam preserving original text and 0-based indices."""

from __future__ import annotations

import re
from typing import List

from .models import TokenItem

# English: words (including internal apostrophes/hyphens like don't, well-known) or punctuation
_EN_TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*|[.,!?;:()\[\]\"'“”‘’—–-]"
)

# Malayalam: Unicode block U+0D00..U+0D7F + ZWNJ/ZWJ (critical for chillu & conjuncts) or punctuation
_ML_TOKEN_PATTERN = re.compile(
    r"[\w\u0D00-\u0D7F\u200C\u200D]+(?:[.-][\w\u0D00-\u0D7F\u200C\u200D]+)*|[.,!?;:()\[\]\"'“”‘’—–-]"
)


def tokenize_english(text: str) -> List[str]:
    """Tokenize an English sentence while preserving original surface forms and casing."""
    if not text or not text.strip():
        return []
    return [tok for tok in _EN_TOKEN_PATTERN.findall(text) if tok.strip()]


def tokenize_malayalam(text: str) -> List[str]:
    """Tokenize a Malayalam sentence while preserving agglutinative forms, ZWNJ/ZWJ, and punctuation."""
    if not text or not text.strip():
        return []
    return [tok for tok in _ML_TOKEN_PATTERN.findall(text) if tok.strip()]


def build_token_items(tokens: List[str]) -> List[TokenItem]:
    """Convert raw token strings into indexed TokenItem models."""
    return [TokenItem(index=idx, token=tok) for idx, tok in enumerate(tokens)]

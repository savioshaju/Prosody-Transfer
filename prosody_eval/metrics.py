"""Unicode normalization and alignment/cleft evaluation metrics."""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from aligner.alignment_utils import strip_punctuation


def normalize_malayalam_nfc(text: str) -> str:
    """Apply Unicode NFC normalization for consistent Malayalam string comparison."""
    return unicodedata.normalize("NFC", (text or "").strip())


def normalize_malayalam_nfd(text: str) -> str:
    """Apply Unicode NFD normalization for encoding diagnostic comparison."""
    return unicodedata.normalize("NFD", (text or "").strip())


def normalize_malayalam_chillu(text: str) -> str:
    """Normalize NFC + Malayalam legacy virama+ZWJ chillus to atomic chillus for diagnostic comparison."""
    s = normalize_malayalam_nfc(text)
    s = s.replace("\u0d28\u0d4d\u200d\u0d31", "\u0d28\u0d4d\u0d31")  # ന്റ
    for seq, ch in (
        ("\u0d30\u0d4d\u200d", "\u0d7c"),
        ("\u0d28\u0d4d\u200d", "\u0d7b"),
        ("\u0d32\u0d4d\u200d", "\u0d7d"),
        ("\u0d33\u0d4d\u200d", "\u0d7e"),
        ("\u0d23\u0d4d\u200d", "\u0d7a"),
    ):
        s = s.replace(seq, ch)
    return s.replace("\u200d", "").replace("\u200c", "")


def compare_malayalam_sentences(pred: str, gold: str) -> Dict[str, Any]:
    """Compare predicted and ground-truth Malayalam sentences across raw, NFC, NFD, and chillu-normalized forms."""
    raw_pred = (pred or "").strip()
    raw_gold = (gold or "").strip()
    nfc_pred = normalize_malayalam_nfc(raw_pred)
    nfc_gold = normalize_malayalam_nfc(raw_gold)
    nfd_pred = normalize_malayalam_nfd(raw_pred)
    nfd_gold = normalize_malayalam_nfd(raw_gold)
    chillu_pred = normalize_malayalam_chillu(raw_pred)
    chillu_gold = normalize_malayalam_chillu(raw_gold)

    raw_match = raw_pred == raw_gold
    nfc_match = nfc_pred == nfc_gold
    nfd_match = nfd_pred == nfd_gold
    chillu_match = chillu_pred == chillu_gold
    encoding_only_diff = (not raw_match) and nfc_match
    chillu_encoding_only_diff = (not nfc_match) and chillu_match

    return {
        "raw_exact_match": raw_match,
        "nfc_exact_match": nfc_match,
        "nfd_exact_match": nfd_match,
        "chillu_exact_match": chillu_match,
        "encoding_only_diff": encoding_only_diff,
        "chillu_encoding_only_diff": chillu_encoding_only_diff,
    }


def parse_binary_labels(raw_value: Any) -> Optional[List[int]]:
    """Parse ground-truth Source_Prosody_labels from JSON/Python list or delimited string."""
    if isinstance(raw_value, list):
        items = raw_value
    elif isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                items = parsed
            else:
                return None
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, list):
                    items = parsed
                else:
                    return None
            except (ValueError, SyntaxError):
                parts = re.split(r"[\s,]+", text.strip("[]"))
                items = [p for p in parts if p != ""]
    else:
        return None

    labels: List[int] = []
    for item in items:
        try:
            val = int(item)
        except (TypeError, ValueError):
            return None
        if val not in (0, 1):
            return None
        labels.append(val)
    return labels


def normalize_english_phrase(phrase: str) -> str:
    """Normalize English phrase for consistent comparison (lowercase, strip outer/token punct)."""
    tokens = [strip_punctuation(t).lower() for t in (phrase or "").strip().split()]
    return " ".join(t for t in tokens if t)


def compute_phrase_match(pred_phrase: str, gold_phrase: str) -> Dict[str, Any]:
    """Compute exact normalized phrase match and token-level phrase F1."""
    norm_pred = normalize_english_phrase(pred_phrase)
    norm_gold = normalize_english_phrase(gold_phrase)
    exact = bool(norm_gold) and (norm_pred == norm_gold)

    pred_toks = norm_pred.split()
    gold_toks = norm_gold.split()
    if not pred_toks and not gold_toks:
        tok_f1 = 1.0
    elif not pred_toks or not gold_toks:
        tok_f1 = 0.0
    else:
        pred_set = set(pred_toks)
        gold_set = set(gold_toks)
        overlap = len(pred_set & gold_set)
        p = overlap / len(pred_set)
        r = overlap / len(gold_set)
        tok_f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    return {
        "phrase_exact_match": exact,
        "phrase_token_f1": round(tok_f1, 4),
    }


@dataclass
class TokenConfusion:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def update(self, pred: List[int], gold: List[int]) -> Tuple[int, int, int]:
        tp = fp = fn = 0
        for p, g in zip(pred, gold):
            if p == 1 and g == 1:
                tp += 1
            elif p == 1 and g == 0:
                fp += 1
            elif p == 0 and g == 1:
                fn += 1
        self.tp += tp
        self.fp += fp
        self.fn += fn
        return tp, fp, fn

    def metrics(self) -> Dict[str, float]:
        precision = self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0
        recall = self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

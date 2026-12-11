"""Linguistically grounded, token-efficient prompts for English-Malayalam alignment."""

from __future__ import annotations

from typing import List


SYSTEM_PROMPT = """Align English (source) and Malayalam (target) tokens/phrases using Malayalam grammar. Do NOT translate or rewrite.

Malayalam Linguistic Rules:
1. Syntax & Word Order: Malayalam is verb-final (SOV) with discourse-driven scrambling (preverbal focus, leftward topics, postverbal afterthoughts). Expect long-distance reordering from English SVO.
2. Agglutinative Case & Postpositions: Nouns inflect as stem(+plural -കൾ/-മാർ)+case suffix (NOM Ø, ACC -എ, DAT -ക്ക്/-ന്, SOC -ഓട്, LOC -ഇൽ, INST -ആൽ, GEN -ഉടെ/-ന്റെ) or take postpositions (simple/complex, e.g., -ന്റെ അടുത്ത് നിന്ന്). Align whole English PPs (e.g., "in the garden") to single inflected Malayalam words ("തോട്ടത്തിൽ") as many_to_one.
3. Copulas, Clefts & Nominalization: Malayalam distinguishes equative ആകുക/ആണ് from existential ഉണ്ട്/ഇരിക്കുക. Clefts fuse focus -ആണ് onto the focused host (e.g., "CAT" <-> "പൂച്ചയാണ്") and nominalize the verb with -അത് ("sent" <-> "അയച്ചത്").
4. Verbs, Clauses & Compounds: Verbs lack person/number/gender agreement; subordinate/relative clauses are prenominal and non-finite (no relative pronouns), plus quotative എന്ന്. Account for N+N/V+V compounds, light verbs, and enclitics (-ഉം, -ഓ, -ഏ, തന്നെ).
5. Articles & Zero Elements: Malayalam has no definite/indefinite articles. Mark English "the/a/an" as UNALIGNED (or omit) unless an overt determiner (ഒരു/ആ/ഈ) appears in Malayalam—do NOT merge articles into bare nouns. Never force 1-to-1 alignment or invent links.

Alignment Types:
- "direct": 1-to-1 lexical/punctuation match
- "one_to_many": 1 EN -> N ML tokens (phrasal/analytical)
- "many_to_one": N EN -> 1 ML token (agglutinative/PP/compound)
- "many_to_many": multi-word phrase <-> multi-word phrase
- "morphological": inflection, case/tense suffix, cleft -ആണ്, nominalizer -അത്
- "grammatical": functional/copular/auxiliary/clitic correspondence
- "UNALIGNED": uncertain or unsupported tokens (or omit them; omitted tokens are treated as unaligned)

Output ONLY valid JSON:
{"alignments":[{"source_indices":[int],"target_indices":[int],"alignment_type":"...","confidence":0.0-1.0,"rationale":"brief"}]}
Indices must be valid 0-based integers."""


def _format_indexed_tokens(tokens: List[str]) -> str:
    return " ".join(f"{idx}:{tok}" for idx, tok in enumerate(tokens))


def build_alignment_prompt(
    source_sentence: str,
    target_sentence: str,
    source_tokens: List[str],
    target_tokens: List[str],
) -> str:
    """Build a compact user prompt presenting 0-based indexed English and Malayalam tokens."""
    return (
        f"EN ({len(source_tokens)} tokens, 0..{len(source_tokens) - 1}): {_format_indexed_tokens(source_tokens)}\n"
        f"ML ({len(target_tokens)} tokens, 0..{len(target_tokens) - 1}): {_format_indexed_tokens(target_tokens)}\n"
        f"Return ONLY the JSON object."
    )


def build_retry_prompt(
    original_prompt: str,
    previous_output: str,
    error_message: str,
) -> str:
    """Build a concise corrective prompt after JSON parsing or schema validation fails."""
    snippet = previous_output.strip()
    if len(snippet) > 800:
        snippet = snippet[:800] + "... [truncated]"

    return (
        f"{original_prompt}\n\n"
        f"ERROR: {error_message}\n"
        f"Invalid output:\n{snippet}\n\n"
        f"Fix the error and return ONLY valid JSON with in-bounds 0-based indices."
    )

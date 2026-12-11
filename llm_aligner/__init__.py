"""Standalone LLM-based English-Malayalam word and phrase alignment package."""

from .client import GeminiClient, LLMClient, LLMClientError, OllamaClient, OpenAICompatibleClient
from .models import AlignmentPair, AlignmentResult, AlignmentType, TokenItem
from .pipeline import LLMAligner, LLMAlignmentError
from .tokenizer import tokenize_english, tokenize_malayalam
from .validator import AlignmentValidationError

__all__ = [
    "AlignmentPair",
    "AlignmentResult",
    "AlignmentType",
    "AlignmentValidationError",
    "GeminiClient",
    "LLMAligner",
    "LLMAlignmentError",
    "LLMClient",
    "LLMClientError",
    "OllamaClient",
    "OpenAICompatibleClient",
    "TokenItem",
    "tokenize_english",
    "tokenize_malayalam",
]

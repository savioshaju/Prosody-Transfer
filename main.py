"""Standalone CLI for the English-Malayalam LLM word and phrase alignment pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from llm_aligner import (
    GeminiClient,
    LLMAligner,
    LLMAlignmentError,
    LLMClientError,
    OllamaClient,
    OpenAICompatibleClient,
)


def _configure_utf8_streams() -> None:
    """Ensure stdout and stderr use UTF-8 on Windows consoles for Malayalam output."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standalone English-Malayalam LLM Word & Phrase Alignment Pipeline (Ollama / Qwen3)",
    )
    parser.add_argument(
        "--en",
        "-e",
        required=True,
        help='English source sentence (e.g., "The CAT sent the book.")',
    )
    parser.add_argument(
        "--ml",
        "-m",
        required=True,
        help='Existing Malayalam translation (e.g., "പൂച്ചയാണ് പുസ്തകം അയച്ചത്.")',
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "openai", "gemini"],
        default="ollama",
        help="LLM backend: 'ollama' (local Ollama), 'gemini' (Google Gemini free-tier API), or 'openai' (any OpenAI-compatible API). Default: ollama.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name (default: qwen3 for ollama, gemini-3.5-flash-lite for gemini, qwen/qwen3-8b for openai)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Server base URL (default: http://localhost:11434 for ollama, http://localhost:1234/v1 for openai)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key for OpenAI-compatible endpoints (or set OPENAI_API_KEY / LLM_API_KEY).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum validation/API retry attempts (default: 3)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="LLM sampling temperature (default: 0.0)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP request timeout in seconds (default: 120.0)",
    )
    parser.add_argument(
        "--no-think",
        action="store_true",
        help="Send think=false to Ollama to disable Qwen3 reasoning trace if supported.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional file path to write the structured JSON output.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact single-line JSON instead of indented JSON.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _configure_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.backend == "gemini":
            client = GeminiClient(
                model=args.model,
                base_url=args.base_url,
                api_key=args.api_key,
                temperature=args.temperature,
                timeout=args.timeout,
            )
        elif args.backend == "openai":
            client = OpenAICompatibleClient(
                model=args.model,
                base_url=args.base_url,
                api_key=args.api_key,
                temperature=args.temperature,
                timeout=args.timeout,
            )
        else:
            client = OllamaClient(
                model=args.model,
                base_url=args.base_url,
                temperature=args.temperature,
                timeout=args.timeout,
                disable_thinking=True if args.no_think else None,
            )
        aligner = LLMAligner(client=client, max_retries=args.max_retries)
        result = aligner.align(source_sentence=args.en, target_sentence=args.ml)
    except (ValueError, LLMClientError, LLMAlignmentError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    json_output = result.model_dump_json(indent=None if args.compact else 2)
    print(json_output)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json_output + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

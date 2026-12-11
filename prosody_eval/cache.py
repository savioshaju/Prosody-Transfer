"""Rate limiting, exponential backoff, and disk caching for Gemini API calls."""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class RetryStats:
    """Tracks API calls, retries, and errors for evaluation reporting."""

    total_requests: int = 0
    cache_hits: int = 0
    retries: int = 0
    rate_limit_errors: int = 0
    transient_errors: int = 0
    fatal_errors: int = 0


class RateLimiter:
    """Thread-safe interval rate limiter based on requests-per-minute (RPM)."""

    def __init__(self, requests_per_minute: float = 12.0) -> None:
        self.min_interval = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_call = time.monotonic()


class AlignmentDiskCache:
    """Persistent JSON-lines cache keyed by (model, source_sentence, input_sentence, target_prosody_word)."""

    def __init__(self, cache_path: Optional[str | Path] = None) -> None:
        self.path = Path(cache_path) if cache_path else None
        self._store: Dict[str, Dict[str, Any]] = {}
        if self.path and self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if "key" in rec and "value" in rec:
                            self._store[rec["key"]] = rec["value"]
                    except json.JSONDecodeError:
                        continue

    @staticmethod
    def _norm(text: str) -> str:
        return " ".join(unicodedata.normalize("NFC", text or "").split())

    @staticmethod
    def make_key(
        model: str,
        source_sentence: str,
        input_sentence: str,
        target_prosody_word: str,
        prompt_version: str = "v2",
    ) -> str:
        payload = (
            f"{prompt_version}\x1f{model}\x1f"
            f"{AlignmentDiskCache._norm(source_sentence)}\x1f"
            f"{AlignmentDiskCache._norm(input_sentence)}\x1f"
            f"{AlignmentDiskCache._norm(target_prosody_word)}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self._store.get(key)

    def set(self, key: str, value: Dict[str, Any]) -> None:
        self._store[key] = value
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def call_with_backoff(
    fn: Callable[[], str],
    rate_limiter: Optional[RateLimiter] = None,
    max_retries: int = 4,
    base_delay: float = 2.0,
    max_delay: float = 60.0,
    stats: Optional[RetryStats] = None,
) -> Tuple[str, int]:
    """Execute an API call with rate limiting and exponential backoff on 429/5xx/timeouts."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        if rate_limiter is not None:
            rate_limiter.wait()
        if stats is not None:
            stats.total_requests += 1
        try:
            return fn(), attempt + 1
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "resource_exhausted" in msg or "rate limit" in msg
            is_transient = is_rate_limit or any(
                code in msg for code in ("500", "502", "503", "504", "timed out", "timeout", "connection")
            )
            if stats is not None:
                if is_rate_limit:
                    stats.rate_limit_errors += 1
                elif is_transient:
                    stats.transient_errors += 1

            if not is_transient or attempt >= max_retries:
                if stats is not None:
                    stats.fatal_errors += 1
                raise

            if stats is not None:
                stats.retries += 1
            delay = min(max_delay, base_delay * (2 ** attempt)) + random.uniform(0.0, 0.5)
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc

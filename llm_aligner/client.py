"""LLM client abstractions and Ollama implementation (defaulting to Qwen3)."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import httpx


def _is_local_url(url: str) -> bool:
    """Return True if the URL targets localhost/loopback (should bypass HTTP_PROXY)."""
    host = (urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


class LLMClientError(RuntimeError):
    """Raised when the LLM backend fails to return a response."""


class LLMClient(ABC):
    """Abstract interface for LLM completion backends."""

    model: str

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send a system and user prompt to the LLM and return the raw text response."""


class OllamaClient(LLMClient):
    """HTTP client for local or remote Ollama servers (e.g., Qwen3)."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 120.0,
        disable_thinking: Optional[bool] = None,
    ) -> None:
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen3")
        raw_url = base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.base_url = raw_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self.disable_thinking = disable_thinking

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Call Ollama /api/chat and return the assistant message content."""
        endpoint = f"{self.base_url}/api/chat"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": "json",
            "stream": False,
            "options": {
                "temperature": self.temperature,
            },
        }
        if self.disable_thinking is not None:
            payload["think"] = not self.disable_thinking

        try:
            with httpx.Client(
                timeout=self.timeout,
                trust_env=not _is_local_url(self.base_url),
            ) as client:
                response = client.post(endpoint, json=payload)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise LLMClientError(
                f"Ollama request timed out after {self.timeout}s at {endpoint} (model={self.model})."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()
            raise LLMClientError(
                f"Ollama HTTP {exc.response.status_code} from {endpoint}: {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMClientError(
                f"Failed to connect to Ollama at {endpoint}: {exc}. "
                f"Ensure Ollama is running and model '{self.model}' is pulled."
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMClientError(f"Ollama returned non-JSON HTTP body: {response.text[:300]}") from exc

        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMClientError(f"Ollama returned empty message content: {data}")

        return content


class OpenAICompatibleClient(LLMClient):
    """HTTP client for OpenAI-compatible /v1/chat/completions endpoints (LM Studio, OpenRouter, Groq, vLLM, etc.)."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 120.0,
    ) -> None:
        self.model = model or os.environ.get("LLM_MODEL", "qwen/qwen3-8b")
        raw_url = base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:1234/v1")
        self.base_url = raw_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY") or ""
        self.temperature = temperature
        self.timeout = timeout

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Call /chat/completions and return the assistant message content."""
        path = urlparse(self.base_url).path.rstrip("/")
        if self.base_url.endswith("/chat/completions"):
            endpoint = self.base_url
        elif path == "":
            endpoint = f"{self.base_url}/v1/chat/completions"
        else:
            endpoint = f"{self.base_url}/chat/completions"
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }

        try:
            with httpx.Client(
                timeout=self.timeout,
                trust_env=not _is_local_url(self.base_url),
            ) as client:
                response = client.post(endpoint, headers=headers, json=payload)
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise LLMClientError(
                f"API request timed out after {self.timeout}s at {endpoint} (model={self.model})."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip()
            raise LLMClientError(
                f"API HTTP {exc.response.status_code} from {endpoint}: {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMClientError(f"Failed to connect to {endpoint}: {exc}") from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMClientError(f"API returned non-JSON HTTP body: {response.text[:300]}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMClientError(f"API returned no choices: {data}")
        content = (choices[0].get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMClientError(f"API returned empty message content: {data}")

        return content


class GeminiClient(OpenAICompatibleClient):
    """Google Gemini API client using Gemini's OpenAI-compatible endpoint (supports free-tier models)."""

    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        timeout: float = 120.0,
    ) -> None:
        resolved_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("LLM_API_KEY")
            or ""
        )
        if not resolved_key:
            raise LLMClientError(
                "Gemini API key is required. Get a free key at https://aistudio.google.com/apikey "
                "and set GEMINI_API_KEY or pass --api-key."
            )
        super().__init__(
            model=model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            base_url=base_url or self.DEFAULT_BASE_URL,
            api_key=resolved_key,
            temperature=temperature,
            timeout=timeout,
        )

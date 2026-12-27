"""LLM adapters. All speak plain HTTP via httpx (no vendor SDKs), stream tokens,
and raise :class:`ExternalServiceError` with a readable message on failure."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from typing import ClassVar, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.components.base import LLM
from app.components.registry import registry
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger
from app.domain.models import ChatMessage

log = get_logger(__name__)


class _GenParams(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    model: str
    temperature: float = Field(0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(1024, ge=16, le=32768)


# --------------------------------------------------------------------------- Ollama


class OllamaParams(_GenParams):
    model: str = Field("llama3.2:3b", description="Any model pulled into Ollama, e.g. qwen2.5:7b")
    num_ctx: int = Field(8192, ge=512, le=131072, description="Context window")
    hide_thinking: bool = Field(True, description="Strip <think> blocks from reasoning models")


@registry.register(
    "ollama",
    label="Ollama (local)",
    description="Local models via Ollama: llama3.2, qwen2.5, gemma3, mistral, deepseek-r1...",
    tags=("local", "ollama"),
)
class OllamaLLM(LLM):
    Params = OllamaParams
    params: OllamaParams

    @property
    def _url(self) -> str:
        return f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"

    def _payload(self, messages: Sequence[ChatMessage], stream: bool) -> dict:
        p = self.params
        return {
            "model": p.model,
            "messages": [m.model_dump() for m in messages],
            "stream": stream,
            "options": {
                "temperature": p.temperature,
                "num_predict": p.max_tokens,
                "num_ctx": p.num_ctx,
            },
        }

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        return "".join(self.stream(messages))

    def stream(self, messages: Sequence[ChatMessage]) -> Iterator[str]:
        timeout = httpx.Timeout(self.settings.llm_timeout_s, connect=10)
        filt = ThinkFilter() if self.params.hide_thinking else None
        try:
            with httpx.stream(
                "POST", self._url, json=self._payload(messages, True), timeout=timeout
            ) as resp:
                if resp.status_code == 404:
                    resp.read()
                    raise ExternalServiceError(
                        f"Ollama model '{self.params.model}' not found. "
                        f"Run: ollama pull {self.params.model}"
                    )
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if err := data.get("error"):
                        raise ExternalServiceError(f"Ollama error: {err}")
                    token = data.get("message", {}).get("content", "")
                    if filt is not None:
                        token = filt.feed(token)
                    if token:
                        yield token
                    if data.get("done"):
                        break
        except httpx.ConnectError as exc:
            raise ExternalServiceError(
                f"Cannot reach Ollama at {self.settings.ollama_base_url}. Is `ollama serve` running?"
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"Ollama request failed: {exc}") from exc

    def list_models(self) -> list[str]:
        """Models currently pulled into the local Ollama (for the UI dropdown)."""
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/tags"
        try:
            resp = httpx.get(url, timeout=5)
            resp.raise_for_status()
        except httpx.HTTPError:
            return []
        return sorted(m["name"] for m in resp.json().get("models", []))


class ThinkFilter:
    """Streaming state machine that drops ``<think>...</think>`` spans, even when
    the tags are split across tokens (as with deepseek-r1 / qwq)."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._inside = False

    def feed(self, token: str) -> str:
        self._buf += token
        out = []
        while True:
            tag = self.CLOSE if self._inside else self.OPEN
            idx = self._buf.find(tag)
            if idx >= 0:
                if not self._inside:
                    out.append(self._buf[:idx])
                self._buf = self._buf[idx + len(tag) :]
                self._inside = not self._inside
                continue
            # keep a possible partial tag at the end of the buffer
            keep = next((n for n in range(len(tag) - 1, 0, -1) if self._buf.endswith(tag[:n])), 0)
            if not self._inside:
                out.append(self._buf[: len(self._buf) - keep])
            self._buf = self._buf[len(self._buf) - keep :]
            break
        return "".join(out)


# --------------------------------------------------------------------------- OpenAI-compatible


class OpenAICompatParams(_GenParams):
    model: str = "gpt-4o-mini"
    base_url: str | None = Field(None, description="Override the endpoint (vLLM, LM Studio, ...)")


class OpenAICompatibleLLM(LLM):
    """Works with any server exposing ``POST /chat/completions`` (OpenAI, Groq,
    Together, vLLM, LM Studio...). Subclasses just pick the URL and key."""

    Params: ClassVar[type[BaseModel]] = OpenAICompatParams
    params: OpenAICompatParams
    secret_name = "openai_api_key"
    provider = "OpenAI"

    def _base_url(self) -> str:
        return (self.params.base_url or self.settings.openai_base_url).rstrip("/")

    def _headers(self) -> dict[str, str]:
        key = self.settings.secret(self.secret_name)
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _payload(self, messages: Sequence[ChatMessage], stream: bool) -> dict:
        p = self.params
        return {
            "model": p.model,
            "messages": [m.model_dump() for m in messages],
            "temperature": p.temperature,
            "max_tokens": p.max_tokens,
            "stream": stream,
        }

    def complete(self, messages: Sequence[ChatMessage]) -> str:
        try:
            resp = httpx.post(
                f"{self._base_url()}/chat/completions",
                headers=self._headers(),
                json=self._payload(messages, False),
                timeout=self.settings.llm_timeout_s,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ExternalServiceError(
                f"{self.provider} error {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"{self.provider} request failed: {exc}") from exc
        return self._clean(resp.json()["choices"][0]["message"]["content"] or "")

    def _clean(self, text: str) -> str:
        """Hook for provider quirks in generated text (identity by default)."""
        return text

    def stream(self, messages: Sequence[ChatMessage]) -> Iterator[str]:
        try:
            with httpx.stream(
                "POST",
                f"{self._base_url()}/chat/completions",
                headers=self._headers(),
                json=self._payload(messages, True),
                timeout=self.settings.llm_timeout_s,
            ) as resp:
                if resp.is_error:
                    resp.read()
                    raise ExternalServiceError(
                        f"{self.provider} error {resp.status_code}: {resp.text[:300]}"
                    )
                for line in resp.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    choices = json.loads(data).get("choices") or [{}]
                    token = choices[0].get("delta", {}).get("content")
                    if token:
                        yield self._clean(token)
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"{self.provider} request failed: {exc}") from exc


registry.register(
    "openai",
    label="OpenAI-compatible",
    description="OpenAI or any OpenAI-compatible server (set base_url for vLLM / LM Studio).",
    secrets=("openai_api_key",),
    tags=("api",),
)(OpenAICompatibleLLM)


class GroqParams(OpenAICompatParams):
    # Groq retired the Llama 3 models in Aug 2026; gpt-oss is its recommended replacement
    model: str = Field(
        "openai/gpt-oss-120b",
        description="e.g. openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.8-27b",
    )
    # Reasoning models spend completion tokens on thinking first, so allow more
    max_tokens: int = Field(2048, ge=16, le=32768)
    reasoning_effort: Literal["low", "medium", "high"] = Field(
        "low", description="gpt-oss models only: more effort = slower, more careful answers"
    )


@registry.register(
    "groq",
    label="Groq (hosted, fast)",
    description="Open models on Groq's LPU inference API. Used by the hosted demo.",
    secrets=("groq_api_key",),
    demo_safe=True,
    tags=("api",),
)
class GroqLLM(OpenAICompatibleLLM):
    Params = GroqParams
    params: GroqParams
    secret_name = "groq_api_key"
    provider = "Groq"

    def _base_url(self) -> str:
        return (self.params.base_url or "https://api.groq.com/openai/v1").rstrip("/")

    def _payload(self, messages: Sequence[ChatMessage], stream: bool) -> dict:
        payload = super()._payload(messages, stream)
        model = self.params.model
        if "gpt-oss" in model:
            # Only the final answer is wanted; the reasoning stays on Groq's side
            payload["reasoning_effort"] = self.params.reasoning_effort
            payload["include_reasoning"] = False
        elif model.startswith("qwen/"):
            payload["reasoning_format"] = "hidden"
        return payload

    # gpt-oss cites as 【1】; the app (and the citation checker) expects [1]
    # gpt-oss cites as 【1】 and puts narrow no-break spaces in "24 months"
    _CITATION_BRACKETS = str.maketrans({"\u3010": "[", "\u3011": "]", "\u202f": " ", "\u00a0": " "})

    def _clean(self, text: str) -> str:
        return text.translate(self._CITATION_BRACKETS)

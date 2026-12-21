"""Upstream providers.

Three real adapters (OpenAI, Anthropic/Claude, and any OpenAI-compatible
server such as Ollama/vLLM for open models) plus a deterministic mock so the
demo and tests run fully offline. All HTTP goes through ``urllib`` — no
third-party dependencies.
"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .pricing import estimate_prompt_tokens, estimate_tokens


@dataclass
class ChatRequest:
    model: str  # requested alias, e.g. "fast"
    messages: list[dict]
    temperature: float | None = None
    max_tokens: int | None = None


@dataclass
class ProviderResponse:
    content: str
    provider: str
    model: str  # concrete upstream model that served the request
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"


class ProviderError(Exception):
    """An upstream failure. ``retryable`` marks 5xx / 429 / timeout / network
    errors as safe to fail over from; other 4xx are surfaced in attempt logs."""

    def __init__(self, provider: str, status: int, message: str, *, retryable: bool) -> None:
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.status = status
        self.message = message
        self.retryable = retryable


class Provider:
    name = "base"

    def complete(self, request: ChatRequest, provider_model: str) -> ProviderResponse:
        raise NotImplementedError


@dataclass
class MockProvider(Provider):
    """Deterministic offline provider. Can be told to fail (always, or the
    first N calls) to exercise failover and the circuit breaker."""

    name: str = "mock"
    always_fail: bool = False
    fail_first_n: int = 0
    fail_status: int = 503
    calls: int = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def complete(self, request: ChatRequest, provider_model: str) -> ProviderResponse:
        with self._lock:
            self.calls += 1
            call_number = self.calls
        if self.always_fail or call_number <= self.fail_first_n:
            raise ProviderError(
                self.name, self.fail_status,
                f"mock provider configured to fail (call {call_number})",
                retryable=self.fail_status >= 500 or self.fail_status == 429,
            )
        last_user = next(
            (m["content"] for m in reversed(request.messages) if m.get("role") == "user"),
            "",
        )
        content = f"[mock:{provider_model}] Echo: {last_user}"
        return ProviderResponse(
            content=content,
            provider=self.name,
            model=provider_model,
            prompt_tokens=estimate_prompt_tokens(request.messages),
            completion_tokens=estimate_tokens(content),
        )


def _post_json(url: str, payload: dict, headers: dict, timeout: float, provider: str) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise ProviderError(
            provider, exc.code, f"upstream HTTP {exc.code}: {body}",
            retryable=exc.code >= 500 or exc.code == 429,
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ProviderError(
            provider, 503, f"upstream unreachable: {exc}", retryable=True
        ) from exc


class OpenAICompatibleProvider(Provider):
    """OpenAI itself, and open-model servers speaking the same API
    (Ollama, vLLM, LM Studio, …) — only the base URL / key differ."""

    def __init__(
        self, name: str, base_url: str, api_key: str | None = None, timeout: float = 60.0
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def build_payload(self, request: ChatRequest, provider_model: str) -> dict:
        payload: dict = {"model": provider_model, "messages": request.messages}
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        return payload

    def complete(self, request: ChatRequest, provider_model: str) -> ProviderResponse:
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = _post_json(
            f"{self.base_url}/chat/completions",
            self.build_payload(request, provider_model),
            headers, self.timeout, self.name,
        )
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"] or ""
            usage = data.get("usage") or {}
            return ProviderResponse(
                content=content,
                provider=self.name,
                model=data.get("model", provider_model),
                prompt_tokens=int(usage.get("prompt_tokens") or estimate_prompt_tokens(request.messages)),
                completion_tokens=int(usage.get("completion_tokens") or estimate_tokens(content)),
                finish_reason=choice.get("finish_reason") or "stop",
            )
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError(
                self.name, 502, f"malformed upstream response: {exc}", retryable=True
            ) from exc


class AnthropicProvider(Provider):
    """Claude via the Messages API. Translates to/from the OpenAI shape:
    ``system`` messages are lifted out, usage fields are renamed."""

    def __init__(
        self, name: str = "anthropic", api_key: str = "",
        base_url: str = "https://api.anthropic.com", timeout: float = 60.0,
    ) -> None:
        self.name = name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def build_payload(self, request: ChatRequest, provider_model: str) -> dict:
        system_parts = [m["content"] for m in request.messages if m.get("role") == "system"]
        messages = [
            {"role": m["role"], "content": m["content"]}
            for m in request.messages
            if m.get("role") in ("user", "assistant")
        ]
        payload: dict = {
            "model": provider_model,
            "messages": messages,
            "max_tokens": request.max_tokens or 1024,  # required by the API
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        return payload

    def complete(self, request: ChatRequest, provider_model: str) -> ProviderResponse:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        data = _post_json(
            f"{self.base_url}/v1/messages",
            self.build_payload(request, provider_model),
            headers, self.timeout, self.name,
        )
        try:
            content = "".join(
                block.get("text", "")
                for block in data.get("content", [])
                if block.get("type") == "text"
            )
            usage = data.get("usage") or {}
            return ProviderResponse(
                content=content,
                provider=self.name,
                model=data.get("model", provider_model),
                prompt_tokens=int(usage.get("input_tokens") or estimate_prompt_tokens(request.messages)),
                completion_tokens=int(usage.get("output_tokens") or estimate_tokens(content)),
                finish_reason=data.get("stop_reason") or "stop",
            )
        except (TypeError, ValueError) as exc:
            raise ProviderError(
                self.name, 502, f"malformed upstream response: {exc}", retryable=True
            ) from exc

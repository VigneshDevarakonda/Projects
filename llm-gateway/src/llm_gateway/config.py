"""Gateway configuration: client API keys, model-alias routes, providers.

Two ways to configure:
- Environment variables (see ``.env.example``) via :func:`default_config`.
- A JSON file (see ``examples/config.example.json``) via :func:`load_config_file`.
  Secrets in the file may be written as ``"env:VAR_NAME"`` references so real
  keys never sit in a committed file.

A *route* maps a client-facing alias (``fast``, ``smart``, ``local``) to an
ordered chain of (provider, concrete model) targets — the failover order.
Targets whose provider is not configured (e.g. no ``OPENAI_API_KEY``) are
skipped at request time, which is why the mock provider is last in every
default chain: the gateway always works offline.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from .providers import AnthropicProvider, MockProvider, OpenAICompatibleProvider, Provider


@dataclass
class ApiKey:
    id: str
    secret: str
    budget_usd: float
    rpm: int  # requests per minute


@dataclass
class RouteTarget:
    provider: str
    model: str


@dataclass
class GatewayConfig:
    api_keys: dict[str, ApiKey]  # secret -> key
    routes: dict[str, list[RouteTarget]]
    providers: dict[str, Provider] = field(default_factory=dict)
    circuit_threshold: int = 3
    circuit_cooldown_seconds: float = 30.0

    def key_by_id(self, key_id: str) -> ApiKey | None:
        return next((k for k in self.api_keys.values() if k.id == key_id), None)


def _resolve_secret(value: str) -> str:
    if value.startswith("env:"):
        return os.environ.get(value[4:], "")
    return value


def default_routes() -> dict[str, list[RouteTarget]]:
    return {
        "fast": [
            RouteTarget("openai", "gpt-4o-mini"),
            RouteTarget("anthropic", "claude-3-5-haiku-latest"),
            RouteTarget("ollama", "llama3.1"),
            RouteTarget("mock", "mock-fast"),
        ],
        "smart": [
            RouteTarget("anthropic", "claude-sonnet-4-5"),
            RouteTarget("openai", "gpt-4o"),
            RouteTarget("ollama", "llama3.1"),
            RouteTarget("mock", "mock-smart"),
        ],
        "local": [
            RouteTarget("ollama", "llama3.1"),
            RouteTarget("mock", "mock-fast"),
        ],
    }


def providers_from_env() -> dict[str, Provider]:
    providers: dict[str, Provider] = {"mock": MockProvider()}
    if os.environ.get("OPENAI_API_KEY"):
        providers["openai"] = OpenAICompatibleProvider(
            "openai",
            os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.environ["OPENAI_API_KEY"],
        )
    if os.environ.get("ANTHROPIC_API_KEY"):
        providers["anthropic"] = AnthropicProvider(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            base_url=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
        )
    ollama_url = os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OPEN_MODEL_BASE_URL")
    if ollama_url:
        providers["ollama"] = OpenAICompatibleProvider("ollama", ollama_url)
    return providers


def _keys_from_env() -> dict[str, ApiKey]:
    raw = os.environ.get("GATEWAY_API_KEYS", "").strip()
    keys: dict[str, ApiKey] = {}
    if raw:
        for entry in raw.split(","):
            parts = [p.strip() for p in entry.split(":")]
            if len(parts) != 4:
                raise ValueError(
                    "GATEWAY_API_KEYS entries must be id:secret:budget_usd:rpm, "
                    f"got {entry!r}"
                )
            key_id, secret, budget, rpm = parts
            keys[secret] = ApiKey(key_id, secret, float(budget), int(rpm))
        return keys
    # Offline-friendly default so the quickstart works with zero setup.
    demo = ApiKey("demo", "sk-demo", budget_usd=5.00, rpm=60)
    return {demo.secret: demo}


def default_config() -> GatewayConfig:
    return GatewayConfig(
        api_keys=_keys_from_env(),
        routes=default_routes(),
        providers=providers_from_env(),
    )


def load_config_file(path: str) -> GatewayConfig:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)

    providers: dict[str, Provider] = {}
    for name, spec in raw.get("providers", {}).items():
        kind = spec.get("type", name)
        if kind == "mock":
            providers[name] = MockProvider(
                name=name,
                always_fail=bool(spec.get("always_fail", False)),
                fail_first_n=int(spec.get("fail_first_n", 0)),
            )
        elif kind == "anthropic":
            providers[name] = AnthropicProvider(
                name=name,
                api_key=_resolve_secret(spec.get("api_key", "env:ANTHROPIC_API_KEY")),
                base_url=spec.get("base_url", "https://api.anthropic.com"),
            )
        elif kind in ("openai", "ollama", "openai-compatible"):
            default_url = (
                "http://localhost:11434/v1" if kind == "ollama"
                else "https://api.openai.com/v1"
            )
            providers[name] = OpenAICompatibleProvider(
                name,
                spec.get("base_url", default_url),
                api_key=_resolve_secret(spec.get("api_key", "")) or None,
            )
        else:
            raise ValueError(f"unknown provider type {kind!r} for provider {name!r}")

    api_keys: dict[str, ApiKey] = {}
    for spec in raw.get("api_keys", []):
        secret = _resolve_secret(spec["secret"])
        api_keys[secret] = ApiKey(
            id=spec["id"], secret=secret,
            budget_usd=float(spec["budget_usd"]), rpm=int(spec["rpm"]),
        )

    routes = {
        alias: [RouteTarget(t["provider"], t["model"]) for t in targets]
        for alias, targets in raw.get("routes", {}).items()
    }
    return GatewayConfig(
        api_keys=api_keys,
        routes=routes or default_routes(),
        providers=providers or providers_from_env(),
        circuit_threshold=int(raw.get("circuit_threshold", 3)),
        circuit_cooldown_seconds=float(raw.get("circuit_cooldown_seconds", 30.0)),
    )

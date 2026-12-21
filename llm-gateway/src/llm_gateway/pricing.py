"""Per-model pricing and token estimation.

Prices are USD per 1,000 tokens (input, output). They are indicative list
prices for budgeting, not billing-grade figures — update them for your
contracts. Unknown models fall back to ``DEFAULT_PRICE`` so spend is never
silently recorded as free.
"""
from __future__ import annotations

import math

# model -> (input_usd_per_1k, output_usd_per_1k)
PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.0100),
    "gpt-4o-mini": (0.00015, 0.0006),
    "claude-sonnet-4-5": (0.003, 0.015),
    "claude-3-5-haiku-latest": (0.0008, 0.004),
    # Local / open models: priced at a nominal infra cost so budgets still bite.
    "llama3.1": (0.0001, 0.0001),
    "mock-fast": (0.0001, 0.0002),
    "mock-smart": (0.0005, 0.0010),
}

DEFAULT_PRICE: tuple[float, float] = (0.001, 0.002)


def price_for(model: str) -> tuple[float, float]:
    if model in PRICING:
        return PRICING[model]
    # Longest-prefix match so dated snapshots (gpt-4o-mini-2024-07-18) price
    # correctly and "gpt-4o" does not shadow "gpt-4o-mini".
    for known, price in sorted(PRICING.items(), key=lambda kv: -len(kv[0])):
        if model.startswith(known):
            return price
    return DEFAULT_PRICE


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    input_price, output_price = price_for(model)
    return (prompt_tokens / 1000) * input_price + (completion_tokens / 1000) * output_price


def estimate_tokens(text: str) -> int:
    """Rough ~4-chars-per-token estimate, used only for pre-flight budget checks."""
    return max(1, math.ceil(len(text) / 4))


def estimate_prompt_tokens(messages: list[dict]) -> int:
    total = 0
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            total += estimate_tokens(content) + 4  # per-message overhead
    return max(1, total)

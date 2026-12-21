"""Core gateway logic, transport-independent (the HTTP layer is a thin shell).

Request pipeline: authenticate -> validate -> rate-limit -> budget check ->
walk the alias's provider chain (skipping unconfigured / circuit-open
providers, failing over on upstream errors) -> price the result -> write the
usage ledger.
"""
from __future__ import annotations

import logging
import time
import uuid

from .config import ApiKey, GatewayConfig
from .errors import GatewayError
from .pricing import cost_usd, estimate_prompt_tokens
from .providers import ChatRequest, ProviderError
from .ratelimit import CircuitBreaker, TokenBucketLimiter
from .store import UsageStore

log = logging.getLogger("llm_gateway")

_VALID_ROLES = {"system", "user", "assistant"}
# Assumed completion size for the pre-flight budget estimate when the client
# does not send max_tokens.
_DEFAULT_MAX_TOKENS = 256


class Gateway:
    def __init__(
        self, config: GatewayConfig, store: UsageStore | None = None,
        limiter: TokenBucketLimiter | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.config = config
        self.store = store or UsageStore()
        self.limiter = limiter or TokenBucketLimiter()
        self.breaker = breaker or CircuitBreaker(
            threshold=config.circuit_threshold,
            cooldown_seconds=config.circuit_cooldown_seconds,
        )

    # -- auth -------------------------------------------------------------
    def authenticate(self, authorization: str | None) -> ApiKey:
        if not authorization or not authorization.startswith("Bearer "):
            raise GatewayError(401, "missing_api_key",
                               "Send your gateway key as 'Authorization: Bearer <key>'.")
        key = self.config.api_keys.get(authorization[len("Bearer "):].strip())
        if key is None:
            raise GatewayError(401, "invalid_api_key", "Unknown gateway API key.")
        return key

    # -- validation -------------------------------------------------------
    @staticmethod
    def _validate(payload: object) -> ChatRequest:
        if not isinstance(payload, dict):
            raise GatewayError(400, "invalid_request", "Request body must be a JSON object.")
        model = payload.get("model")
        if not isinstance(model, str) or not model:
            raise GatewayError(400, "invalid_request", "'model' (a route alias) is required.")
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise GatewayError(400, "invalid_request", "'messages' must be a non-empty list.")
        for i, message in enumerate(messages):
            if not isinstance(message, dict):
                raise GatewayError(400, "invalid_request", f"messages[{i}] must be an object.")
            if message.get("role") not in _VALID_ROLES:
                raise GatewayError(
                    400, "invalid_request",
                    f"messages[{i}].role must be one of {sorted(_VALID_ROLES)}.")
            if not isinstance(message.get("content"), str) or not message["content"]:
                raise GatewayError(400, "invalid_request",
                                   f"messages[{i}].content must be a non-empty string.")
        max_tokens = payload.get("max_tokens")
        if max_tokens is not None and (not isinstance(max_tokens, int) or max_tokens <= 0):
            raise GatewayError(400, "invalid_request", "'max_tokens' must be a positive integer.")
        temperature = payload.get("temperature")
        if temperature is not None and not isinstance(temperature, (int, float)):
            raise GatewayError(400, "invalid_request", "'temperature' must be a number.")
        return ChatRequest(model=model, messages=messages,
                           temperature=temperature, max_tokens=max_tokens)

    # -- chat -------------------------------------------------------------
    def handle_chat(self, authorization: str | None, payload: object) -> dict:
        key = self.authenticate(authorization)
        request = self._validate(payload)

        chain = self.config.routes.get(request.model)
        if not chain:
            raise GatewayError(
                404, "unknown_model",
                f"No route for model alias {request.model!r}. "
                f"Known aliases: {sorted(self.config.routes)}.")

        allowed, retry_after = self.limiter.allow(key.id, key.rpm)
        if not allowed:
            raise GatewayError(
                429, "rate_limit_exceeded",
                f"Rate limit of {key.rpm} requests/minute exceeded for key {key.id!r}.",
                retry_after=retry_after,
                details={"limit_rpm": key.rpm},
            )

        # Pre-flight budget check using the first configured target's pricing,
        # so a request that would blow the cap never reaches a provider.
        spend = self.store.spend_usd(key.id)
        first_model = next(
            (t.model for t in chain if t.provider in self.config.providers),
            chain[0].model,
        )
        estimated = cost_usd(
            first_model,
            estimate_prompt_tokens(request.messages),
            request.max_tokens or _DEFAULT_MAX_TOKENS,
        )
        if spend + estimated > key.budget_usd:
            raise GatewayError(
                429, "budget_exceeded",
                f"Budget for key {key.id!r} would be exceeded: "
                f"spent ${spend:.6f} of ${key.budget_usd:.2f}, "
                f"this request estimated at ${estimated:.6f}.",
                details={"spent_usd": round(spend, 6), "budget_usd": key.budget_usd,
                         "estimated_cost_usd": round(estimated, 6)},
            )

        attempts: list[dict] = []
        started = time.monotonic()
        for target in chain:
            provider = self.config.providers.get(target.provider)
            if provider is None:
                attempts.append({"provider": target.provider, "model": target.model,
                                 "outcome": "skipped_unconfigured"})
                continue
            if not self.breaker.allow(target.provider):
                attempts.append({"provider": target.provider, "model": target.model,
                                 "outcome": "skipped_circuit_open"})
                log.warning("circuit open for %s, skipping", target.provider)
                continue
            try:
                response = provider.complete(request, target.model)
            except ProviderError as exc:
                self.breaker.record_failure(target.provider)
                attempts.append({"provider": target.provider, "model": target.model,
                                 "outcome": "error", "status": exc.status,
                                 "retryable": exc.retryable, "error": exc.message})
                log.warning("provider %s (%s) failed: %s — failing over",
                            target.provider, target.model, exc.message)
                continue

            self.breaker.record_success(target.provider)
            cost = cost_usd(response.model, response.prompt_tokens, response.completion_tokens)
            latency_ms = (time.monotonic() - started) * 1000
            self.store.record(
                api_key_id=key.id, requested_model=request.model,
                provider=response.provider, provider_model=response.model,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                cost_usd=cost, status="success", latency_ms=latency_ms,
            )
            failed_over = any(a["outcome"] == "error" for a in attempts)
            log.info("served alias=%s provider=%s model=%s cost=$%.6f failover=%s",
                     request.model, response.provider, response.model, cost, failed_over)
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": request.model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": response.content},
                    "finish_reason": response.finish_reason,
                }],
                "usage": {
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "total_tokens": response.prompt_tokens + response.completion_tokens,
                },
                # Non-standard extension: who actually served it and at what cost.
                "x_gateway": {
                    "provider": response.provider,
                    "provider_model": response.model,
                    "cost_usd": round(cost, 6),
                    "failover": failed_over,
                    "attempts": attempts + [{
                        "provider": target.provider, "model": target.model,
                        "outcome": "success",
                    }],
                },
            }

        latency_ms = (time.monotonic() - started) * 1000
        self.store.record(
            api_key_id=key.id, requested_model=request.model, provider=None,
            provider_model=None, prompt_tokens=0, completion_tokens=0, cost_usd=0.0,
            status="error", latency_ms=latency_ms,
            error="all providers in chain failed or were unavailable",
        )
        raise GatewayError(
            502, "all_providers_failed",
            f"Every provider for alias {request.model!r} failed or is unavailable.",
            details={"attempts": attempts},
        )

    # -- introspection ----------------------------------------------------
    def usage(self, authorization: str | None) -> dict:
        key = self.authenticate(authorization)
        spend = self.store.spend_usd(key.id)
        return {
            "api_key_id": key.id,
            "budget_usd": key.budget_usd,
            "spent_usd": round(spend, 6),
            "remaining_usd": round(max(0.0, key.budget_usd - spend), 6),
            "rate_limit_rpm": key.rpm,
            **self.store.summary(key.id),
        }

    def health(self) -> dict:
        return {
            "status": "ok",
            "providers_configured": sorted(self.config.providers),
            "routes": {
                alias: [f"{t.provider}:{t.model}" for t in targets]
                for alias, targets in self.config.routes.items()
            },
            "circuit_breakers": self.breaker.snapshot(),
        }

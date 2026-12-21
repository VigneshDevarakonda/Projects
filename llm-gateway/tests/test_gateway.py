import unittest

from llm_gateway.config import ApiKey, GatewayConfig, RouteTarget
from llm_gateway.errors import GatewayError
from llm_gateway.gateway import Gateway
from llm_gateway.pricing import cost_usd, price_for
from llm_gateway.providers import AnthropicProvider, ChatRequest, MockProvider
from llm_gateway.ratelimit import CircuitBreaker, TokenBucketLimiter
from llm_gateway.store import UsageStore

CHAT = {"model": "fast", "messages": [{"role": "user", "content": "hello gateway"}]}


def make_gateway(*, budget=1.0, rpm=60, primary=None, secondary=None, **kw):
    config = GatewayConfig(
        api_keys={"sk-test": ApiKey("test", "sk-test", budget_usd=budget, rpm=rpm)},
        routes={"fast": [RouteTarget("primary", "mock-fast"),
                         RouteTarget("secondary", "mock-fast")]},
        providers={
            "primary": primary or MockProvider(name="primary"),
            "secondary": secondary or MockProvider(name="secondary"),
        },
        **kw,
    )
    return Gateway(config, store=UsageStore())


class AuthAndValidationTests(unittest.TestCase):
    def test_missing_and_invalid_key_are_401(self):
        gw = make_gateway()
        for header, code in [(None, "missing_api_key"), ("Bearer sk-nope", "invalid_api_key")]:
            with self.assertRaises(GatewayError) as ctx:
                gw.handle_chat(header, CHAT)
            self.assertEqual(ctx.exception.status, 401)
            self.assertEqual(ctx.exception.code, code)

    def test_validation_errors_are_400(self):
        gw = make_gateway()
        bad_payloads = [
            {},
            {"model": "fast"},
            {"model": "fast", "messages": []},
            {"model": "fast", "messages": [{"role": "root", "content": "hi"}]},
            {"model": "fast", "messages": [{"role": "user", "content": ""}]},
            {"model": "fast", "messages": [{"role": "user", "content": "hi"}],
             "max_tokens": -1},
        ]
        for payload in bad_payloads:
            with self.assertRaises(GatewayError) as ctx:
                gw.handle_chat("Bearer sk-test", payload)
            self.assertEqual(ctx.exception.status, 400, payload)

    def test_unknown_alias_is_404(self):
        gw = make_gateway()
        with self.assertRaises(GatewayError) as ctx:
            gw.handle_chat("Bearer sk-test", {**CHAT, "model": "nope"})
        self.assertEqual(ctx.exception.status, 404)
        self.assertEqual(ctx.exception.code, "unknown_model")


class RoutingAndFailoverTests(unittest.TestCase):
    def test_primary_serves_when_healthy(self):
        gw = make_gateway()
        result = gw.handle_chat("Bearer sk-test", CHAT)
        self.assertEqual(result["x_gateway"]["provider"], "primary")
        self.assertFalse(result["x_gateway"]["failover"])
        self.assertEqual(result["choices"][0]["message"]["role"], "assistant")
        self.assertGreater(result["usage"]["total_tokens"], 0)

    def test_failover_to_secondary(self):
        gw = make_gateway(primary=MockProvider(name="primary", always_fail=True))
        result = gw.handle_chat("Bearer sk-test", CHAT)
        self.assertEqual(result["x_gateway"]["provider"], "secondary")
        self.assertTrue(result["x_gateway"]["failover"])
        outcomes = [a["outcome"] for a in result["x_gateway"]["attempts"]]
        self.assertEqual(outcomes, ["error", "success"])

    def test_all_providers_failing_is_502_and_recorded(self):
        gw = make_gateway(
            primary=MockProvider(name="primary", always_fail=True),
            secondary=MockProvider(name="secondary", always_fail=True),
        )
        with self.assertRaises(GatewayError) as ctx:
            gw.handle_chat("Bearer sk-test", CHAT)
        self.assertEqual(ctx.exception.status, 502)
        self.assertEqual(ctx.exception.code, "all_providers_failed")
        self.assertEqual(len(ctx.exception.details["attempts"]), 2)
        summary = gw.store.summary("test")
        self.assertEqual((summary["requests"], summary["successes"]), (1, 0))

    def test_unconfigured_provider_is_skipped(self):
        config = GatewayConfig(
            api_keys={"sk-test": ApiKey("test", "sk-test", 1.0, 60)},
            routes={"fast": [RouteTarget("openai", "gpt-4o-mini"),
                             RouteTarget("mock", "mock-fast")]},
            providers={"mock": MockProvider()},
        )
        result = Gateway(config, store=UsageStore()).handle_chat("Bearer sk-test", CHAT)
        self.assertEqual(result["x_gateway"]["provider"], "mock")
        self.assertEqual(result["x_gateway"]["attempts"][0]["outcome"],
                         "skipped_unconfigured")

    def test_circuit_breaker_skips_dead_provider(self):
        now = [0.0]
        primary = MockProvider(name="primary", always_fail=True)
        config = GatewayConfig(
            api_keys={"sk-test": ApiKey("test", "sk-test", 10.0, 600)},
            routes={"fast": [RouteTarget("primary", "mock-fast"),
                             RouteTarget("secondary", "mock-fast")]},
            providers={"primary": primary, "secondary": MockProvider(name="secondary")},
            circuit_threshold=2, circuit_cooldown_seconds=30.0,
        )
        gw = Gateway(config, store=UsageStore(),
                     breaker=CircuitBreaker(2, 30.0, clock=lambda: now[0]))
        gw.handle_chat("Bearer sk-test", CHAT)
        gw.handle_chat("Bearer sk-test", CHAT)
        self.assertEqual(primary.calls, 2)
        result = gw.handle_chat("Bearer sk-test", CHAT)  # circuit now open
        self.assertEqual(primary.calls, 2, "open circuit must not call the provider")
        self.assertEqual(result["x_gateway"]["attempts"][0]["outcome"],
                         "skipped_circuit_open")
        now[0] += 31.0  # cooldown elapsed: provider is tried again
        gw.handle_chat("Bearer sk-test", CHAT)
        self.assertEqual(primary.calls, 3)


class BudgetAndRateLimitTests(unittest.TestCase):
    def test_rate_limit_is_429_with_distinct_code(self):
        now = [0.0]
        gw = make_gateway(rpm=2)
        gw.limiter = TokenBucketLimiter(clock=lambda: now[0])
        gw.handle_chat("Bearer sk-test", CHAT)
        gw.handle_chat("Bearer sk-test", CHAT)
        with self.assertRaises(GatewayError) as ctx:
            gw.handle_chat("Bearer sk-test", CHAT)
        self.assertEqual(ctx.exception.status, 429)
        self.assertEqual(ctx.exception.code, "rate_limit_exceeded")
        self.assertGreater(ctx.exception.retry_after, 0)
        now[0] += 30.0  # half a minute refills one token at rpm=2
        gw.handle_chat("Bearer sk-test", CHAT)

    def test_tiny_budget_rejected_before_calling_provider(self):
        primary = MockProvider(name="primary")
        gw = make_gateway(budget=0.000001, primary=primary)
        with self.assertRaises(GatewayError) as ctx:
            gw.handle_chat("Bearer sk-test", CHAT)
        self.assertEqual(ctx.exception.status, 429)
        self.assertEqual(ctx.exception.code, "budget_exceeded")
        self.assertEqual(primary.calls, 0)

    def test_budget_exhausted_by_spend(self):
        # Pre-flight estimate for this call is ~$0.000052 and actual spend
        # ~$0.000003, so a $0.000053 budget fits the first call but the
        # second call's estimate would push spend over the cap.
        gw = make_gateway(budget=0.000053)
        gw.handle_chat("Bearer sk-test", {**CHAT, "max_tokens": 256})
        with self.assertRaises(GatewayError) as ctx:
            gw.handle_chat("Bearer sk-test", {**CHAT, "max_tokens": 256})
        self.assertEqual(ctx.exception.code, "budget_exceeded")


class CostAccountingTests(unittest.TestCase):
    def test_cost_recorded_in_ledger_and_usage(self):
        gw = make_gateway()
        result = gw.handle_chat("Bearer sk-test", CHAT)
        expected = cost_usd("mock-fast", result["usage"]["prompt_tokens"],
                            result["usage"]["completion_tokens"])
        self.assertAlmostEqual(result["x_gateway"]["cost_usd"], round(expected, 6))
        usage = gw.usage("Bearer sk-test")
        self.assertEqual(usage["requests"], 1)
        self.assertAlmostEqual(usage["spent_usd"], round(expected, 6))
        self.assertAlmostEqual(usage["remaining_usd"],
                               round(1.0 - expected, 6))
        self.assertEqual(usage["by_provider"][0]["provider"], "primary")

    def test_pricing_prefix_and_fallback(self):
        self.assertEqual(price_for("gpt-4o-mini-2024-07-18"), price_for("gpt-4o-mini"))
        self.assertGreater(cost_usd("some-unknown-model", 1000, 1000), 0)

    def test_anthropic_payload_translation(self):
        provider = AnthropicProvider(api_key="test")
        payload = provider.build_payload(
            ChatRequest(model="smart", messages=[
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "Hi"},
            ]),
            "claude-sonnet-4-5",
        )
        self.assertEqual(payload["system"], "Be terse.")
        self.assertEqual(payload["messages"], [{"role": "user", "content": "Hi"}])
        self.assertEqual(payload["max_tokens"], 1024)


if __name__ == "__main__":
    unittest.main()

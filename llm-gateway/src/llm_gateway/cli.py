"""CLI: ``serve``, ``demo`` (fully offline, scripted), and ``usage``."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request

from .config import ApiKey, GatewayConfig, RouteTarget, default_config, load_config_file
from .gateway import Gateway
from .providers import MockProvider
from .server import make_server, serve
from .store import UsageStore


def _demo_gateway(db_path: str) -> Gateway:
    """Primary mock always fails, secondary succeeds — so every successful
    demo request also demonstrates failover. Three keys isolate the
    success / rate-limit / budget scenarios."""
    config = GatewayConfig(
        api_keys={
            "sk-demo": ApiKey("demo", "sk-demo", budget_usd=1.00, rpm=60),
            "sk-limited": ApiKey("limited", "sk-limited", budget_usd=1.00, rpm=2),
            "sk-broke": ApiKey("broke", "sk-broke", budget_usd=0.000001, rpm=60),
        },
        routes={
            "fast": [
                RouteTarget("mock-primary", "mock-fast"),
                RouteTarget("mock-secondary", "mock-fast"),
            ],
        },
        providers={
            "mock-primary": MockProvider(name="mock-primary", always_fail=True),
            "mock-secondary": MockProvider(name="mock-secondary"),
        },
    )
    return Gateway(config, store=UsageStore(db_path))


def _call(base: str, path: str, key: str | None = None, payload: dict | None = None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def run_demo() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        gateway = _demo_gateway(os.path.join(tmp, "demo-usage.db"))
        server = make_server(gateway, "127.0.0.1", 0)  # ephemeral port
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        chat = {"model": "fast",
                "messages": [{"role": "user", "content": "Say hello in one line."}]}
        failures = 0

        def check(label: str, condition: bool, detail: str) -> None:
            nonlocal failures
            print(f"{'PASS' if condition else 'FAIL'}  {label}: {detail}")
            if not condition:
                failures += 1

        try:
            print(f"Demo gateway on {base} (mock providers, no network, no keys)\n")

            status, body = _call(base, "/health")
            check("health", status == 200 and body["status"] == "ok",
                  f"GET /health -> {status}, providers={body.get('providers_configured')}")

            status, body = _call(base, "/v1/chat/completions", "sk-demo", chat)
            gw = body.get("x_gateway", {})
            check("success + failover",
                  status == 200 and gw.get("provider") == "mock-secondary"
                  and gw.get("failover") is True,
                  f"primary failed, served by {gw.get('provider')} "
                  f"({gw.get('provider_model')}), cost=${gw.get('cost_usd')}, "
                  f"reply={body['choices'][0]['message']['content']!r}")

            status, body = _call(base, "/v1/chat/completions", "sk-nope", chat)
            check("auth", status == 401 and body["error"]["code"] == "invalid_api_key",
                  f"bad key -> {status} {body['error']['code']}")

            results = [_call(base, "/v1/chat/completions", "sk-limited", chat)
                       for _ in range(3)]
            codes = [r[0] for r in results]
            check("rate limit",
                  codes == [200, 200, 429]
                  and results[2][1]["error"]["code"] == "rate_limit_exceeded",
                  f"rpm=2 key, 3 requests -> {codes}, "
                  f"third code={results[2][1]['error']['code']}, "
                  f"retry_after={results[2][1]['error'].get('retry_after_seconds')}s")

            status, body = _call(base, "/v1/chat/completions", "sk-broke", chat)
            check("budget exceeded",
                  status == 429 and body["error"]["code"] == "budget_exceeded",
                  f"budget=$0.000001 key -> {status} {body['error']['code']}: "
                  f"{body['error']['message']}")

            status, body = _call(base, "/v1/usage", "sk-demo")
            check("usage ledger",
                  status == 200 and body["requests"] == 1 and body["spent_usd"] > 0,
                  f"GET /v1/usage -> spent=${body['spent_usd']} of "
                  f"${body['budget_usd']}, by_provider={body['by_provider']}")
        finally:
            server.shutdown()
            server.server_close()
            gateway.store.close()

        print("\nDemo " + ("FAILED" if failures else "succeeded — all scenarios behaved as expected."))
        return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-gateway", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="start the HTTP gateway")
    p_serve.add_argument("--host", default=os.environ.get("GATEWAY_HOST", "127.0.0.1"))
    p_serve.add_argument("--port", type=int,
                         default=int(os.environ.get("GATEWAY_PORT", "8080")))
    p_serve.add_argument("--db", default=os.environ.get("GATEWAY_DB", "usage.db"))
    p_serve.add_argument("--config", help="JSON config file (see examples/)")

    sub.add_parser("demo", help="offline scripted demo: failover, rate limit, budget")

    p_usage = sub.add_parser("usage", help="print the usage ledger summary as JSON")
    p_usage.add_argument("--db", default=os.environ.get("GATEWAY_DB", "usage.db"))
    p_usage.add_argument("--key-id", help="limit to one API key id")

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    if args.command == "demo":
        return run_demo()
    if args.command == "usage":
        store = UsageStore(args.db)
        print(json.dumps(store.summary(args.key_id), indent=2))
        store.close()
        return 0
    # serve
    config = load_config_file(args.config) if args.config else default_config()
    gateway = Gateway(config, store=UsageStore(args.db))
    serve(gateway, args.host, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())

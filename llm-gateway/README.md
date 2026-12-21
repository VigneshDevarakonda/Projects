# LLM Gateway

One OpenAI-compatible proxy that every model call in your stack goes through —
so budgets, rate limits, provider failover, and cost accounting live in a
single place instead of being re-implemented (badly) in every service.

Clients send `POST /v1/chat/completions` with a gateway-issued key and a
model **alias** (`fast`, `smart`, `local`). The gateway authenticates the key,
enforces its per-minute rate limit and USD budget, walks the alias's ordered
provider chain (OpenAI → Claude → an open model on Ollama → …) until one
answers, prices the call from real token usage, and writes it to a SQLite
ledger you can query per key.

**Standard library only.** Python 3.11+, no `pip install` needed to run the
demo, the tests, or the server. With no upstream API keys configured, a
deterministic mock provider serves traffic, so everything below works offline.

## Quickstart (verified)

```bash
git clone <this-repo> && cd llm-gateway

# 1. Offline scripted demo: failover, auth, rate limit, budget, usage ledger
PYTHONPATH=src python3 -m llm_gateway demo

# 2. Tests (18 tests, no network)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 3. Run the gateway (mock provider until you add real keys — see below)
PYTHONPATH=src python3 -m llm_gateway serve --port 8080 --db usage.db
```

In another terminal:

```bash
curl -s localhost:8080/health

curl -s localhost:8080/v1/chat/completions \
  -H 'Authorization: Bearer sk-demo' \
  -H 'Content-Type: application/json' \
  -d '{"model":"fast","messages":[{"role":"user","content":"Say hello in one line."}]}'

curl -s localhost:8080/v1/usage -H 'Authorization: Bearer sk-demo'

# Or inspect the ledger from the CLI:
PYTHONPATH=src python3 -m llm_gateway usage --db usage.db
```

Optionally `pip install -e .` gives you the `llm-gateway` console script;
nothing else changes.

### What the demo proves

```
PASS  health: GET /health -> 200, providers=['mock-primary', 'mock-secondary']
PASS  success + failover: primary failed, served by mock-secondary (mock-fast), ...
PASS  auth: bad key -> 401 invalid_api_key
PASS  rate limit: rpm=2 key, 3 requests -> [200, 200, 429], third code=rate_limit_exceeded
PASS  budget exceeded: budget=$0.000001 key -> 429 budget_exceeded: ...
PASS  usage ledger: GET /v1/usage -> spent=$3e-06 of $1.0, ...
```

## API

| Endpoint | Auth | Description |
|---|---|---|
| `POST /v1/chat/completions` | Bearer gateway key | OpenAI-shaped chat completion. `model` is a route alias. Response adds an `x_gateway` extension: serving provider/model, `cost_usd`, whether failover happened, and the full attempt log. Also sets `X-Gateway-Provider` / `X-Gateway-Cost-Usd` headers. |
| `GET /v1/usage` | Bearer gateway key | That key's budget, spend, remaining, request/token totals, and per-provider breakdown. |
| `GET /health` | none | Configured providers, route chains, circuit-breaker state. |

Errors are structured — branch on `error.code`, not the message:

```json
{"error": {"code": "budget_exceeded", "message": "...", "type": "rate_limit_error",
           "details": {"spent_usd": 4.98, "budget_usd": 5.0, "estimated_cost_usd": 0.05}}}
```

| Status | Codes |
|---|---|
| 400 | `invalid_request`, `invalid_json` |
| 401 | `missing_api_key`, `invalid_api_key` |
| 404 | `unknown_model`, `not_found` |
| 429 | `rate_limit_exceeded` (with `Retry-After`), `budget_exceeded` — deliberately distinct codes so clients can back off vs. stop |
| 502 | `all_providers_failed` (with per-provider `details.attempts`) |

## Architecture

```mermaid
flowchart LR
    C[Client apps] -->|"Bearer gateway key<br/>model: fast / smart / local"| G
    subgraph G[LLM Gateway]
        A[Auth] --> V[Validate] --> R[Token-bucket<br/>rate limit] --> B[Budget check<br/>pre-flight estimate]
        B --> F{Failover chain<br/>+ circuit breaker}
        F --> L[(SQLite usage<br/>ledger)]
    end
    F -->|1st| OAI[OpenAI]
    F -->|2nd| ANT[Anthropic / Claude]
    F -->|3rd| OLL[Ollama / vLLM<br/>open models]
    F -->|last| MOCK[Mock<br/>offline fallback]
```

Request pipeline: authenticate → validate → rate-limit → budget check → walk
the provider chain (skipping unconfigured and circuit-open providers, failing
over on 5xx / 429 / timeout / network errors) → price from actual token usage
→ record in the ledger.

```
src/llm_gateway/
  gateway.py    core pipeline (transport-independent)
  server.py     stdlib http.server shell
  providers.py  OpenAI, Anthropic, OpenAI-compatible (Ollama), mock adapters
  config.py     env + JSON config, route aliases, API keys
  pricing.py    per-model price table, token/cost estimation
  ratelimit.py  token bucket + circuit breaker (injectable clocks)
  store.py      SQLite usage/cost ledger
  errors.py     structured error type
  cli.py        serve / demo / usage commands
tests/          unittest: routing, failover, budgets, rate limits, auth,
                cost accounting, circuit breaker, HTTP integration
examples/       config.example.json
```

## Configuration

Environment variables (see `.env.example`), or a JSON file passed with
`serve --config examples/config.example.json` (secrets there may be
`"env:VAR_NAME"` references so real keys never sit in a committed file).

| Variable | Default | Meaning |
|---|---|---|
| `GATEWAY_API_KEYS` | `demo:sk-demo:5.00:60` | Client keys as `id:secret:budget_usd:rpm`, comma-separated |
| `GATEWAY_DB` | `usage.db` | SQLite ledger path |
| `GATEWAY_HOST` / `GATEWAY_PORT` | `127.0.0.1` / `8080` | Listen address |
| `OPENAI_API_KEY` | — | Enables the OpenAI provider |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Override for Azure/proxies |
| `ANTHROPIC_API_KEY` | — | Enables the Claude provider |
| `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | |
| `OLLAMA_BASE_URL` | — | Enables open models, e.g. `http://localhost:11434/v1` (any OpenAI-compatible server: Ollama, vLLM, LM Studio) |

### Adding real keys

```bash
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
export OLLAMA_BASE_URL=http://localhost:11434/v1   # optional, for open models
export GATEWAY_API_KEYS='team-a:sk-pick-a-real-secret:25.00:120,team-b:sk-another:5.00:30'
PYTHONPATH=src python3 -m llm_gateway serve --port 8080 --db usage.db
```

Providers only join the chain when configured; unconfigured targets are
skipped (and shown as `skipped_unconfigured` in the attempt log), which is why
the same config works offline and in production. Default routes:

| Alias | Chain |
|---|---|
| `fast` | OpenAI `gpt-4o-mini` → Claude Haiku → Ollama `llama3.1` → mock |
| `smart` | Claude Sonnet → OpenAI `gpt-4o` → Ollama `llama3.1` → mock |
| `local` | Ollama `llama3.1` → mock |

Edit `default_routes()` in `config.py`, or define your own chains in the JSON
config.

## Design decisions & trade-offs

- **Aliases, not model names, at the edge.** Clients ask for `fast`/`smart`;
  the gateway owns which concrete model serves it. Swapping providers or
  renegotiating a model is a config change, not a deploy of every client.
- **Pre-flight budget check, post-hoc exact pricing.** Before calling a
  provider, cost is estimated (~4 chars/token, `max_tokens` or 256 assumed
  completion) and rejected if it would exceed the cap — a blown budget never
  reaches a paid API. After the call, the ledger records cost from the
  provider's real token usage. Trade-off: a conservative estimate can reject
  a request that would actually have fit; that is the safe direction for a
  spend cap.
- **Token bucket rate limiting** (capacity = rpm, continuous refill) allows
  legitimate bursts while bounding sustained rate, unlike a fixed window
  which allows 2× bursts at window edges.
- **Circuit breaker per provider** (3 consecutive failures → 30 s cooldown):
  a dead upstream stops adding its timeout latency to every request, and
  recovers automatically.
- **Failover on any upstream error, with attempts logged.** A 401/404 from
  one provider (bad key, retired model) is exactly when you want the next
  provider to serve; the attempt log in `x_gateway` / the 502 body makes the
  masking visible rather than silent. Retryable (5xx/429/timeout) vs not is
  recorded per attempt.
- **SQLite ledger.** Zero-ops, survives restarts, trivially queryable
  (`usage` CLI, or `sqlite3 usage.db`). The store is one small class behind
  three methods, so swapping in Postgres is contained.
- **Stdlib only.** `http.server` + `urllib` + `sqlite3`. No dependency
  supply-chain, instant clone-and-run. The cost: no streaming, no HTTP/2,
  thread-per-request — fine for an internal gateway, not a public edge.

## Failure modes

| Failure | Behaviour |
|---|---|
| Primary provider 5xx / timeout | Fail over to next in chain; attempt logged; breaker counts it |
| Provider down repeatedly | Circuit opens after 3 failures; skipped for 30 s, then retried |
| All providers fail | `502 all_providers_failed` with every attempt; failure recorded in ledger at $0 |
| Provider not configured (no key) | Skipped silently in chain (`skipped_unconfigured`) |
| Client over rate limit | `429 rate_limit_exceeded` + `Retry-After` |
| Client over budget | `429 budget_exceeded` before any provider call, with spend details |
| Bad/missing gateway key | `401`, no provider call, nothing recorded |
| Malformed request | `400` with the offending field named |
| Upstream returns garbage | Treated as retryable `502` from that provider → failover |

## Limitations & roadmap

- **No streaming** (`stream: true` is not honoured yet) — the biggest gap vs.
  a production gateway; needs chunked relay in `server.py` and usage
  accounting from the final chunk.
- **In-memory rate limiter / breaker** — correct for one process; horizontal
  scaling needs shared state (Redis) or sticky routing.
- **Pricing table is indicative list prices** in `pricing.py` — update for
  your contracts; unknown models get a non-zero default so spend is never
  silently free. Local models carry a nominal infra cost so budgets still bite.
- **No per-key model allowlists, prompt caching, request logging/redaction,
  or admin API** for key management — keys are config, rotated by restart.
- Roadmap: streaming, Redis-backed limits, per-key alias allowlists,
  latency-based routing (pick fastest healthy provider), cost/latency
  dashboards off the ledger, OpenTelemetry traces per attempt.

## License

MIT

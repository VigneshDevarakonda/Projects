# AI Engineering Projects

[![Tests](https://github.com/VigneshDevarakonda/Projects/actions/workflows/tests.yml/badge.svg)](https://github.com/VigneshDevarakonda/Projects/actions/workflows/tests.yml)

Production-minded AI systems and from-scratch builds, each runnable end to end
offline — Python 3.11+, standard library only, no API
keys needed for the demos and tests. Each project documents its architecture, design trade-offs,
and failure modes in its own README.

## 1. [Agent Orchestration System](agent-orchestration-system/)

A supervisor agent that plans a goal and delegates to specialist agents
(research → analysis → writing), with persistent SQLite memory across runs
and human-in-the-loop approval gates for risky steps, low-confidence output,
and failures after retries.

```sh
cd agent-orchestration-system
PYTHONPATH=src python3 -m agent_orchestrator demo
PYTHONPATH=src python3 -m unittest discover -s tests -v   # 19 tests
```

## 2. [LLM Gateway](llm-gateway/)

One OpenAI-compatible proxy (`POST /v1/chat/completions`) that every model
call goes through: per-API-key budgets and rate limits, cost accounting in a
SQLite usage ledger, and automatic failover with a circuit breaker across
OpenAI, Claude (Anthropic), and open-model providers (Ollama/vLLM), plus an
offline mock provider.

```sh
cd llm-gateway
PYTHONPATH=src python3 -m llm_gateway demo
PYTHONPATH=src python3 -m unittest discover -s tests -v   # 18 tests
```

## 3. [RAG Pipeline with Hybrid Search](rag-hybrid-search/)

Grounded question answering over company documents: BM25 keyword search and
vector search fused with Reciprocal Rank Fusion, answers composed only from
retrieved chunks, and every claim carrying a `[doc#chunk]` citation that a
verify step checks against the source text. Questions the docs cannot answer
are refused instead of guessed. Eval: recall@3 1.00, 29/29 citations verified.

```sh
cd rag-hybrid-search
python3 scripts/demo.py
python3 eval/run_eval.py
PYTHONPATH=src python3 -m unittest discover -s tests -v   # 19 tests
```



## 4. [Duck Ai — GitHub Issue Fixer Agent](github-issue-agent/)

An agent that reads a GitHub issue, explores the repo, proposes a fix diff,
verifies it by running the repo's tests in a sandbox, and iterates until green.

```sh
cd github-issue-agent
python3 -m issue_agent demo
python3 -m unittest discover -s tests -v   # 9 tests
```


## 5. [Rocket Lander RL](rocket-lander-rl/)

Train an AI to land a Falcon-style rocket in the browser: neuroevolution,
reward-shaping sliders, and a futuristic Earth → Mars → Earth mission mode.
Live: https://vigneshdevarakonda.github.io/rocket/

## Why these projects

Hiring teams have seen enough chatbots. These projects aim to show the parts
that make AI systems hold up in production: orchestration with memory and
human oversight, cost/rate-limit/failover control over model calls, and
retrieval whose answers can be checked.

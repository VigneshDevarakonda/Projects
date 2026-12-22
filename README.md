# AI Engineering Projects

[![Tests](https://github.com/VigneshDevarakonda/Projects/actions/workflows/tests.yml/badge.svg)](https://github.com/VigneshDevarakonda/Projects/actions/workflows/tests.yml)

Production-minded AI systems and from-scratch builds, each runnable end to end
offline — Python 3.11+, mostly standard library only (Vgpt uses NumPy), no API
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

## 4. [Starfall Survival](starfall-survival/)

An original browser space-survival game: an astronaut stranded on a purple
alien planet fights escalating waves of aliens while managing health and a
constantly draining oxygen supply. Vanilla JavaScript + Canvas, all art
drawn procedurally, pure game-balancing logic separated into `logic.js`
with unit tests. WASD to move, mouse to aim, click/Space to shoot; touch
joystick + auto-fire on mobile.

```sh
cd starfall-survival
python3 -m http.server 8000   # then open http://localhost:8000
node --test                   # 14 tests
```

## 5. [Vgpt — GPT from Scratch](vgpt/)

A character-level GPT built from scratch: own reverse-mode autograd over NumPy,
multi-head causal self-attention, layer norm, Adam training, temperature/top-k
generation. Demo training drops loss 3.29 → 0.28 and generates recognisable text.

```sh
cd vgpt && pip install -r requirements.txt
python3 -m vgpt.cli train && python3 -m vgpt.cli generate --prompt "the rocket "
python3 -m unittest discover -s tests -v   # 8 tests
```

## 6. [RAG from Scratch](rag-from-scratch/)

Every RAG stage hand-built, no frameworks: loader, chunker, TF-IDF embeddings,
cosine vector store, retriever, cited extractive answers with refusal.

```sh
cd rag-from-scratch
python3 -m rag_from_scratch demo
python3 -m unittest discover -s tests -v   # 9 tests
```

## 7. [Duck Ai — GitHub Issue Fixer Agent](github-issue-agent/)

An agent that reads a GitHub issue, explores the repo, proposes a fix diff,
verifies it by running the repo's tests in a sandbox, and iterates until green.

```sh
cd github-issue-agent
python3 -m issue_agent demo
python3 -m unittest discover -s tests -v   # 9 tests
```

## 8. [MCP Server](mcp-server/)

A Model Context Protocol server from scratch: JSON-RPC 2.0 over stdio,
tools/resources/prompts, five tools, Claude Desktop + Cursor config included.

```sh
cd mcp-server
python3 examples/client_demo.py
python3 -m unittest discover -s tests -v   # 23 tests
```

## 9. [RAG Evals](rag-evals/)

A 50-question evaluation harness: exact match, token F1, recall@k, MRR, citation
and refusal accuracy, failure analysis, config comparison. Baseline scores 44/50.

```sh
cd rag-evals
python3 -m rag_evals run
python3 -m unittest discover -s tests -v   # 9 tests
```

## 10. [Rocket Lander RL](rocket-lander-rl/)

Train an AI to land a Falcon-style rocket in the browser: neuroevolution,
reward-shaping sliders, and a futuristic Earth → Mars → Earth mission mode.
Live: https://vigneshdevarakonda.github.io/rocket/

## Why these projects

Hiring teams have seen enough chatbots. These projects aim to show the parts
that make AI systems hold up in production: orchestration with memory and
human oversight, cost/rate-limit/failover control over model calls, and
retrieval whose answers can be checked.

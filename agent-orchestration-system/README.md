# Agent Orchestration System

A supervisor agent that breaks a goal into steps, delegates each step to a
specialist agent, remembers what it learns across runs, and pauses for a
human whenever a step is risky, low-confidence, or failing.

Built to run **fully offline with zero dependencies** (Python 3.11+
standard library only): the bundled specialist agents are deterministic and
extractive, so the demo and tests need no API key and no network. Real LLM
agents plug in behind the same protocol — see
[Plugging in a real LLM](#plugging-in-a-real-llm).

## Why this shape?

Most agent demos are a single prompt in a trench coat. The interesting
engineering problems start when several agents cooperate:

- **Who decides what happens next?** A supervisor owns the plan and the
  state machine; specialists only do one job and report back.
- **What survives a restart?** Everything that matters — runs, steps,
  approvals, facts, traces — lives in SQLite, so a paused run can be
  approved and resumed by a different process, hours later.
- **When does a human get involved?** Not "whenever the model feels like
  it", but at three explicit, persisted gates (below).

## Architecture

```mermaid
flowchart TD
    CLI[CLI / demo] --> SUP[Supervisor]
    SUP -->|plan: research → analysis → writing| REG[Agent registry<br/>by capability]
    REG --> R[Researcher]
    REG --> A[Analyst]
    REG --> W[Writer]
    R -.->|same Agent protocol| LLM[LLM agent<br/>optional, env-configured]
    SUP <--> MEM[(SQLite memory<br/>runs · steps · facts<br/>approvals · trace)]
    SUP -->|risky / low-confidence / failed step| HITL{Human approval<br/>gate}
    HITL -->|approve| SUP
    HITL -->|reject| ABORT[Run rejected<br/>nothing downstream runs]
    SUP --> TRACE[Structured JSON trace<br/>persisted + optional stderr]
```

### The three human-in-the-loop gates

| Gate | Trigger | On approve | On reject |
| --- | --- | --- | --- |
| Risky step | Goal implies an external/irreversible action (`publish`, `send`, `delete`, `deploy`, `pay`, …); flagged **before** the step runs | Step executes | Run aborted, step never runs |
| Low confidence | Agent reports `confidence < 0.65` (configurable) or flags its own output risky | Output accepted, downstream steps continue | Run aborted |
| Failure escalation | Step raised/timed out on every attempt (`max_retries`, default 2) | Failed step is skipped, run continues with the gap noted | Run aborted |

Every gate writes a pending `approvals` row and sets the run to
`awaiting_approval`. Decisions are recorded with a timestamp and note, and
deciding the same approval twice is an error.

### Memory

Three kinds, kept separate in one SQLite file:

- **Episodic** — `runs` + `steps`: goal, plan, per-step agent, attempts,
  output, confidence, error. This is what makes pause/resume work.
- **Semantic** — `facts`: durable key/value facts and preferences. Agents
  write facts during a run (e.g. `last_research_topic`); the supervisor
  recalls all facts into every step's context, so a remembered
  `preferred_tone` shapes later runs. Humans can set facts too.
- **Audit** — `approvals` + `trace_events`: every human decision and every
  structured trace event, in order.

## Quickstart

No install step — run from the repo root with `PYTHONPATH=src`
(Python 3.11+). All commands below were verified as written.

```bash
# 1. End-to-end demo: memory + delegation + approval pause/resume, offline
PYTHONPATH=src python3 -m agent_orchestrator demo

# 2. A safe goal runs straight through (research → analysis → writing)
PYTHONPATH=src python3 -m agent_orchestrator run "Summarise the risks of onboarding new engineers"

# 3. A risky goal pauses before the final step
PYTHONPATH=src python3 -m agent_orchestrator run "Publish a summary of the onboarding risks"
#    Run 3: awaiting_approval
#    Paused for human approval (approval id: 1)
#    ...

# 4. See what's waiting, then approve (resumes the run) or reject it
PYTHONPATH=src python3 -m agent_orchestrator approvals
PYTHONPATH=src python3 -m agent_orchestrator approve 1 --note "looks good"
# PYTHONPATH=src python3 -m agent_orchestrator reject 1

# 5. Inspect history, steps, trace, and remembered facts
PYTHONPATH=src python3 -m agent_orchestrator list-runs
PYTHONPATH=src python3 -m agent_orchestrator show-run 3 --trace
PYTHONPATH=src python3 -m agent_orchestrator memory list
PYTHONPATH=src python3 -m agent_orchestrator memory set preferred_tone "concise and direct"
```

Useful flags:

- `--db path/to/file.db` (before the subcommand) — choose the SQLite memory
  file; default is `./agent_memory.db`. Use a throwaway path for a clean demo.
- `run --auto-approve` — approve every gate automatically (scripting/CI).
- `run --json` — machine-readable outcome.
- `--trace-json` — stream structured JSON trace events to stderr.
- `approve <id> --no-resume` then `resume <run_id>` — record a decision now,
  continue the run later (e.g. from another process).

Low-confidence gate, offline: goals mentioning `unknown`/`unverifiable`
make the researcher report low confidence, e.g.
`run "Summarise the unknown and unverifiable claims"` pauses for review.

### Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
# Ran 19 tests ... OK
```

Coverage: delegation order and trace completeness, custom-agent
pluggability, memory persistence across reopen, preference recall,
risky-gate approve/reject, paused-run survival across restart,
low-confidence gate, retry-then-succeed, failure escalation
(approve-to-skip and reject-to-abort), step timeout, and the CLI
demo + pause/approve flow.

## Project layout

```
src/agent_orchestrator/
  supervisor.py   # planning, delegation, retries/timeouts, HITL gates
  agents.py       # Agent protocol + deterministic researcher/analyst/writer
  llm.py          # optional OpenAI-compatible LLM agent (urllib, env config)
  memory.py       # SQLite store: runs, steps, approvals, facts, trace
  models.py       # dataclasses + status enums shared everywhere
  tracing.py      # structured JSON trace events
  cli.py          # run / demo / approve / reject / resume / memory / ...
tests/            # unittest suite (19 tests, offline)
examples/demo.py  # demo entry point without PYTHONPATH juggling
pyproject.toml    # packaging; zero runtime dependencies
```

## Design decisions & trade-offs

- **Deterministic agents by default.** Extractive, rule-based specialists
  make the orchestration logic — the actual subject of this project —
  testable offline and reproducibly. Intelligence is a plug-in, not a
  prerequisite. Trade-off: bundled output quality is illustrative, not
  smart.
- **State machine in SQLite, not in memory.** The supervisor is stateless
  between calls; it reconstructs a run from `steps` + `approvals` on every
  `resume()`. That is what makes human approval asynchronous for real.
  Trade-off: single-writer SQLite is not a multi-tenant job queue.
- **Capability-based delegation.** The plan asks for `research` /
  `analysis` / `writing`; the registry maps capabilities to agents.
  Swapping or adding an agent never touches the supervisor.
- **Confidence is a contract, not a vibe.** Agents must return a calibrated
  `confidence` in `[0, 1]`; the threshold is supervisor config. The LLM
  agent deliberately returns a neutral 0.8 rather than inventing a score —
  risky-step gating, not a made-up number, protects irreversible actions.
- **Retries before escalation, escalation before failure.** Transient
  errors retry with the attempt count persisted; only exhausted retries
  bother a human, and the human chooses skip-vs-abort with the error in
  front of them.
- **`--auto-approve` exists but is explicit.** Scripting needs a
  non-interactive path; it is opt-in per invocation and every auto-decision
  is still written to the audit log.

## What breaks / failure modes

- **Agent raises or hangs** → retried up to `max_retries`, then escalated.
  Step timeouts use a worker thread; Python cannot kill a hung thread, so
  a timed-out agent is *abandoned*, not terminated — a truly wedged agent
  can leak a thread until process exit. Production fix: run agents in
  subprocesses/workers with hard kills.
- **Human never responds** → the run stays `awaiting_approval` forever.
  There is no approval expiry/reminder yet (roadmap).
- **Risk detection is keyword-based** (`publish`, `delete`, …). It will
  miss paraphrases and false-positive on "publish" in a research topic.
  It is a demo-grade classifier behind a one-function seam
  (`goal_is_risky`) meant to be replaced.
- **Facts are last-write-wins** with no provenance-weighted merging; two
  agents writing the same key will overwrite each other.
- **Plan is a fixed 3-step pipeline.** Branching/parallel plans need a
  DAG scheduler; the step table already stores position/status, so this is
  an extension, not a rewrite.
- **SQLite concurrency** — one connection guarded by a lock; fine for a
  CLI/single service, not for many concurrent writers.

## Plugging in a real LLM

`llm.py` provides `OpenAICompatibleAgent`, an `Agent`-protocol
implementation talking to any OpenAI-compatible `/chat/completions`
endpoint via `urllib` (still zero dependencies). Configure via environment
— the key is never logged or persisted:

```bash
AGENT_LLM_API_KEY=... \
AGENT_LLM_MODEL=gpt-4o-mini \
AGENT_LLM_BASE_URL=https://api.openai.com/v1 \
PYTHONPATH=src python3 -m agent_orchestrator --use-llm run "Summarise onboarding risks"
```

Local servers with an OpenAI-compatible API (e.g. Ollama, LM Studio) work
the same way with their base URL and any dummy key. LLM HTTP failures are
raised as normal step failures, so retries and human escalation apply
unchanged. To write your own agent, implement `name`, `capabilities`, and
`run(context) -> AgentResult`, then `supervisor.register_agent(...)`.

## Roadmap

- LLM-based planner producing branching/parallel DAG plans
- Approval expiry, reminders, and notification channels (email/Slack)
- Per-fact provenance and conflict resolution in semantic memory
- Subprocess-isolated agents with hard timeouts and resource limits
- Web UI for approvals and trace inspection
- Postgres-backed store for concurrent writers

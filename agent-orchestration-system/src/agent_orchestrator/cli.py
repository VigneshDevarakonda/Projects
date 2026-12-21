"""Command-line interface.

Examples (from the repo root, no install needed):

    PYTHONPATH=src python -m agent_orchestrator demo
    PYTHONPATH=src python -m agent_orchestrator run "Summarise onboarding risks"
    PYTHONPATH=src python -m agent_orchestrator run "Publish the release notes"
    PYTHONPATH=src python -m agent_orchestrator approvals
    PYTHONPATH=src python -m agent_orchestrator approve 1
    PYTHONPATH=src python -m agent_orchestrator list-runs
    PYTHONPATH=src python -m agent_orchestrator memory list
"""

from __future__ import annotations

import argparse
import json
import sys

from .agents import default_agents
from .memory import MemoryStore
from .models import RunOutcome, RunStatus
from .supervisor import Supervisor
from .tracing import Tracer


def _print_outcome(outcome: RunOutcome, as_json: bool = False) -> int:
    if as_json:
        print(json.dumps({
            "run_id": outcome.run_id,
            "status": outcome.status.value,
            "pending_approval_id": outcome.pending_approval_id,
            "pause_reason": outcome.pause_reason,
            "result": outcome.result,
        }, indent=2))
    else:
        print(f"Run {outcome.run_id}: {outcome.status.value}")
        if outcome.paused:
            print(f"Paused for human approval (approval id: "
                  f"{outcome.pending_approval_id})")
            print(f"Reason: {outcome.pause_reason}")
            print(f"Next: approve {outcome.pending_approval_id}  |  "
                  f"reject {outcome.pending_approval_id}")
        if outcome.result:
            print("\n--- Result ---")
            print(outcome.result)
    return 1 if outcome.status in (RunStatus.REJECTED, RunStatus.FAILED) else 0


def _build_supervisor(args: argparse.Namespace, store: MemoryStore) -> Supervisor:
    agents = default_agents()
    if getattr(args, "use_llm", False):
        from .llm import llm_agents_from_env

        agents = list(llm_agents_from_env())
    tracer = Tracer(
        stream=sys.stderr if getattr(args, "trace_json", False) else None,
        store=store,
    )
    return Supervisor(store, agents=agents, tracer=tracer)


def _demo(supervisor: Supervisor, store: MemoryStore) -> int:
    print("== Demo: memory + delegation + human-in-the-loop (offline) ==\n")

    print("1) Remembering a preference...")
    store.set_fact("preferred_tone", "concise and direct")
    print("   preferred_tone = concise and direct\n")

    print("2) Safe goal: supervisor delegates research -> analysis -> writing")
    outcome = supervisor.run("Summarise the risks of onboarding new engineers")
    _print_outcome(outcome)
    print()

    print("3) Risky goal: final step pauses for human approval")
    outcome = supervisor.run("Publish a summary of the onboarding risks")
    _print_outcome(outcome)
    if outcome.paused and outcome.pending_approval_id is not None:
        print("\n   [demo] Human reviews and approves, then the run resumes...")
        outcome = supervisor.decide_and_resume(
            outcome.pending_approval_id, approved=True, note="demo approval"
        )
        _print_outcome(outcome)
    print()

    print("4) Memory recalled across runs (persisted in SQLite):")
    for key, value in store.list_facts().items():
        print(f"   {key} = {value}")
    print("\n5) Runs so far:")
    for run in store.list_runs(limit=10):
        print(f"   #{run.id} [{run.status.value}] {run.goal}")
    return 0 if outcome.status is RunStatus.COMPLETED else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-orchestrator",
        description="Supervisor agent with persistent memory and human approval gates.",
    )
    parser.add_argument("--db", default="agent_memory.db",
                        help="SQLite memory file (default: agent_memory.db)")
    parser.add_argument("--use-llm", action="store_true",
                        help="use LLM agents from AGENT_LLM_* env vars")
    parser.add_argument("--trace-json", action="store_true",
                        help="emit structured JSON trace events to stderr")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run a goal through the supervisor")
    p.add_argument("goal")
    p.add_argument("--auto-approve", action="store_true",
                   help="approve every human gate automatically (scripting)")
    p.add_argument("--json", action="store_true", help="machine-readable output")

    sub.add_parser("demo", help="offline end-to-end demo incl. approval pause/resume")

    p = sub.add_parser("list-runs", help="list recent runs")
    p.add_argument("--limit", type=int, default=20)

    p = sub.add_parser("show-run", help="show a run, its steps, and optionally trace")
    p.add_argument("run_id", type=int)
    p.add_argument("--trace", action="store_true")

    sub.add_parser("approvals", help="list pending human approvals")

    for name in ("approve", "reject"):
        p = sub.add_parser(name, help=f"{name} a pending approval and resume the run")
        p.add_argument("approval_id", type=int)
        p.add_argument("--note", default=None)
        p.add_argument("--no-resume", action="store_true",
                       help="record the decision without resuming yet")

    p = sub.add_parser("resume", help="resume a paused run")
    p.add_argument("run_id", type=int)
    p.add_argument("--auto-approve", action="store_true")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("memory", help="inspect or set remembered facts")
    mem = p.add_subparsers(dest="memory_command", required=True)
    mem.add_parser("list")
    p_get = mem.add_parser("get")
    p_get.add_argument("key")
    p_set = mem.add_parser("set")
    p_set.add_argument("key")
    p_set.add_argument("value")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = MemoryStore(args.db)
    try:
        supervisor = _build_supervisor(args, store)
        cmd = args.command

        if cmd == "demo":
            return _demo(supervisor, store)
        if cmd == "run":
            return _print_outcome(
                supervisor.run(args.goal, auto_approve=args.auto_approve),
                as_json=args.json,
            )
        if cmd == "resume":
            return _print_outcome(
                supervisor.resume(args.run_id, auto_approve=args.auto_approve),
                as_json=args.json,
            )
        if cmd in ("approve", "reject"):
            approved = cmd == "approve"
            if args.no_resume:
                approval = store.decide_approval(args.approval_id, approved, args.note)
                print(f"Approval {approval.id}: {approval.status.value} "
                      f"(run {approval.run_id} not resumed yet; "
                      f"use: resume {approval.run_id})")
                return 0
            return _print_outcome(
                supervisor.decide_and_resume(args.approval_id, approved, args.note)
            )
        if cmd == "approvals":
            pending = store.list_pending_approvals()
            if not pending:
                print("No pending approvals.")
            for a in pending:
                print(f"approval {a.id} | run {a.run_id} | step {a.step_id} | {a.reason}")
            return 0
        if cmd == "list-runs":
            runs = store.list_runs(limit=args.limit)
            if not runs:
                print("No runs yet. Try: demo")
            for run in runs:
                print(f"#{run.id} [{run.status.value}] {run.created_at}  {run.goal}")
            return 0
        if cmd == "show-run":
            run = store.get_run(args.run_id)
            if run is None:
                print(f"run {args.run_id} not found", file=sys.stderr)
                return 2
            print(f"Run {run.id}: [{run.status.value}] {run.goal}")
            for step in store.list_steps(run.id):
                conf = f" conf={step.confidence:.2f}" if step.confidence is not None else ""
                print(f"  {step.position}. {step.agent_name:<12} "
                      f"[{step.status.value}] attempts={step.attempts}{conf} "
                      f"{step.title}")
                if step.error:
                    print(f"     error: {step.error}")
            if run.result:
                print("\n--- Result ---\n" + run.result)
            if args.trace:
                print("\n--- Trace (JSON) ---")
                for event in store.list_trace(run.id):
                    print(json.dumps(event))
            return 0
        if cmd == "memory":
            if args.memory_command == "list":
                facts = store.list_facts()
                if not facts:
                    print("No facts remembered yet.")
                for key, value in facts.items():
                    print(f"{key} = {value}")
                return 0
            if args.memory_command == "get":
                value = store.get_fact(args.key)
                if value is None:
                    print(f"no fact named '{args.key}'", file=sys.stderr)
                    return 2
                print(value)
                return 0
            if args.memory_command == "set":
                store.set_fact(args.key, args.value)
                print(f"{args.key} = {args.value}")
                return 0
        return 2
    except (KeyError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())

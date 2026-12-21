"""Supervisor: plans a goal, delegates to specialists, gates risky work.

Human-in-the-loop gates (all persisted, so a paused run survives restarts):

1. **Risky step** - flagged before execution (e.g. a goal that asks to
   publish/send/delete/deploy). The step does not run until approved.
2. **Low confidence / agent-flagged output** - the step ran, but its result
   is held for review before downstream agents consume it.
3. **Failure escalation** - a step that raises or times out is retried
   ``max_retries`` times, then escalated: approve to skip it and continue,
   reject to abort the run.

Rejecting any gate aborts the run as ``rejected``; nothing downstream runs.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from .agents import Agent, default_agents
from .memory import MemoryStore
from .models import (
    AgentContext,
    AgentResult,
    ApprovalStatus,
    RunOutcome,
    RunStatus,
    StepRecord,
    StepStatus,
    TaskSpec,
)
from .tracing import Tracer

_RISKY_VERBS = (
    "publish", "send", "email", "delete", "deploy", "pay", "purchase",
    "transfer", "post", "release", "book", "cancel",
)


def goal_is_risky(goal: str) -> bool:
    return bool(re.search(rf"\b({'|'.join(_RISKY_VERBS)})\b", goal.lower()))


class Supervisor:
    def __init__(
        self,
        store: MemoryStore,
        agents: list[Agent] | None = None,
        confidence_threshold: float = 0.65,
        max_retries: int = 2,
        step_timeout_seconds: float | None = 30.0,
        tracer: Tracer | None = None,
    ) -> None:
        self.store = store
        self.confidence_threshold = confidence_threshold
        self.max_retries = max_retries
        self.step_timeout_seconds = step_timeout_seconds
        self.tracer = tracer or Tracer(store=store)
        self._by_capability: dict[str, Agent] = {}
        self._by_name: dict[str, Agent] = {}
        for agent in agents if agents is not None else default_agents():
            self.register_agent(agent)

    # -- registry / planning ---------------------------------------------
    def register_agent(self, agent: Agent) -> None:
        self._by_name[agent.name] = agent
        for capability in agent.capabilities:
            self._by_capability[capability] = agent

    def plan(self, goal: str) -> list[TaskSpec]:
        """Deterministic 3-step plan; swap this method for an LLM planner."""
        risky = goal_is_risky(goal)
        return [
            TaskSpec(
                title="Research the goal",
                description=f"Gather findings relevant to: {goal}",
                capability="research",
            ),
            TaskSpec(
                title="Analyse findings",
                description="Weigh trade-offs, risks, and gaps in the findings.",
                capability="analysis",
            ),
            TaskSpec(
                title="Produce final output",
                description=(
                    "Write the final deliverable"
                    + (" and prepare it for the requested external action."
                       if risky else ".")
                ),
                capability="writing",
                risky=risky,
            ),
        ]

    # -- public API --------------------------------------------------------
    def run(self, goal: str, auto_approve: bool = False) -> RunOutcome:
        goal = goal.strip()
        if not goal:
            raise ValueError("goal must not be empty")
        tasks = self.plan(goal)
        missing = [t.capability for t in tasks if t.capability not in self._by_capability]
        if missing:
            raise ValueError(f"no agent registered for capabilities: {missing}")
        run_id = self.store.create_run(goal)
        self.tracer.emit("run_created", run_id, goal=goal)
        for position, task in enumerate(tasks):
            agent = self._by_capability[task.capability]
            self.store.add_step(run_id, position, agent.name, task)
        self.tracer.emit(
            "plan_created", run_id,
            steps=[{"title": t.title, "capability": t.capability, "risky": t.risky}
                   for t in tasks],
        )
        return self._execute(run_id, auto_approve=auto_approve)

    def resume(self, run_id: int, auto_approve: bool = False) -> RunOutcome:
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(f"run {run_id} not found")
        if run.status in (RunStatus.COMPLETED, RunStatus.REJECTED, RunStatus.FAILED):
            return RunOutcome(run_id, run.status, result=run.result)
        self.tracer.emit("run_resumed", run_id)
        return self._execute(run_id, auto_approve=auto_approve)

    def decide_and_resume(
        self, approval_id: int, approved: bool, note: str | None = None
    ) -> RunOutcome:
        approval = self.store.decide_approval(approval_id, approved, note)
        self.tracer.emit(
            "approval_decided", approval.run_id,
            approval_id=approval_id,
            decision=approval.status.value,
            note=note,
        )
        return self.resume(approval.run_id)

    # -- execution engine --------------------------------------------------
    def _pause(self, run_id: int, approval_id: int, reason: str) -> RunOutcome:
        self.store.update_run(run_id, RunStatus.AWAITING_APPROVAL)
        self.tracer.emit("run_paused", run_id, approval_id=approval_id, reason=reason)
        return RunOutcome(
            run_id, RunStatus.AWAITING_APPROVAL,
            pending_approval_id=approval_id, pause_reason=reason,
        )

    def _request_approval(
        self, step: StepRecord, reason: str, auto_approve: bool
    ) -> int | None:
        """Return a pending approval id to pause on, or None if auto-approved."""
        approval_id = self.store.create_approval(step.run_id, step.id, reason)
        self.tracer.emit(
            "approval_requested", step.run_id,
            approval_id=approval_id, step_id=step.id,
            agent=step.agent_name, reason=reason,
        )
        if auto_approve:
            self.store.decide_approval(approval_id, True, note="auto-approved")
            self.tracer.emit(
                "approval_decided", step.run_id,
                approval_id=approval_id, decision="approved", note="auto-approved",
            )
            return None
        return approval_id

    def _execute(self, run_id: int, auto_approve: bool) -> RunOutcome:
        run = self.store.get_run(run_id)
        assert run is not None
        self.store.update_run(run_id, RunStatus.RUNNING)
        prior_outputs: dict[str, str] = {}

        for step in self.store.list_steps(run_id):
            if step.status is StepStatus.COMPLETED:
                if step.output:
                    prior_outputs[step.capability] = step.output
                continue
            if step.status is StepStatus.SKIPPED:
                continue
            if step.status in (StepStatus.REJECTED, StepStatus.FAILED):
                status = (RunStatus.REJECTED if step.status is StepStatus.REJECTED
                          else RunStatus.FAILED)
                self.store.update_run(run_id, status)
                return RunOutcome(run_id, status)

            # A gate was already raised for this step: apply the decision.
            if step.status in (
                StepStatus.AWAITING_APPROVAL,
                StepStatus.AWAITING_REVIEW,
                StepStatus.FAILED_AWAITING_APPROVAL,
            ):
                approval = self.store.latest_approval_for_step(step.id)
                if approval is None or approval.status is ApprovalStatus.PENDING:
                    reason = approval.reason if approval else "Awaiting human approval."
                    approval_id = (
                        approval.id if approval
                        else self.store.create_approval(run_id, step.id, reason)
                    )
                    return self._pause(run_id, approval_id, reason)
                if approval.status is ApprovalStatus.REJECTED:
                    return self._abort_rejected(run_id, step)
                # Approved:
                if step.status is StepStatus.AWAITING_REVIEW:
                    self.store.update_step(step.id, status=StepStatus.COMPLETED)
                    self.tracer.emit("step_completed", run_id, step_id=step.id,
                                     agent=step.agent_name, after_review=True)
                    if step.output:
                        prior_outputs[step.capability] = step.output
                    continue
                if step.status is StepStatus.FAILED_AWAITING_APPROVAL:
                    self.store.update_step(step.id, status=StepStatus.SKIPPED)
                    self.tracer.emit("step_skipped", run_id, step_id=step.id,
                                     agent=step.agent_name,
                                     reason="human approved skipping failed step")
                    continue
                # AWAITING_APPROVAL + approved -> fall through and execute.

            # Gate 1: risky steps need approval *before* they run.
            if step.risky and step.status is StepStatus.PENDING:
                reason = (
                    f"Risky step '{step.title}' by agent '{step.agent_name}' "
                    "requires human approval before execution."
                )
                self.store.update_step(step.id, status=StepStatus.AWAITING_APPROVAL)
                pending = self._request_approval(step, reason, auto_approve)
                if pending is not None:
                    return self._pause(run_id, pending, reason)

            outcome = self._execute_step(run, step, prior_outputs, auto_approve)
            if outcome is not None:  # paused
                return outcome

        outputs = [
            s.output for s in self.store.list_steps(run_id)
            if s.status is StepStatus.COMPLETED and s.output
        ]
        result = outputs[-1] if outputs else "Run completed; all steps were skipped."
        self.store.update_run(run_id, RunStatus.COMPLETED, result=result)
        self.tracer.emit("run_completed", run_id)
        return RunOutcome(run_id, RunStatus.COMPLETED, result=result)

    def _abort_rejected(self, run_id: int, step: StepRecord) -> RunOutcome:
        self.store.update_step(step.id, status=StepStatus.REJECTED)
        self.store.update_run(run_id, RunStatus.REJECTED)
        self.tracer.emit("run_rejected", run_id, step_id=step.id,
                         agent=step.agent_name)
        return RunOutcome(run_id, RunStatus.REJECTED)

    def _execute_step(
        self,
        run,
        step: StepRecord,
        prior_outputs: dict[str, str],
        auto_approve: bool,
    ) -> RunOutcome | None:
        """Run one step with retries. Returns a pause outcome or None."""
        task = TaskSpec(step.title, step.description, step.capability, step.risky)
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 2):
            self.store.update_step(
                step.id, status=StepStatus.RUNNING, attempts=attempt, error=None
            )
            self.tracer.emit("step_started", run.id, step_id=step.id,
                             agent=step.agent_name, attempt=attempt)
            context = AgentContext(
                goal=run.goal,
                task=task,
                prior_outputs=dict(prior_outputs),
                facts=self.store.list_facts(),  # recalled fresh each step
                attempt=attempt,
            )
            try:
                agent = self._by_name.get(step.agent_name)
                if agent is None:
                    raise RuntimeError(f"agent '{step.agent_name}' is not registered")
                result = self._call_agent(agent, context)
            except Exception as exc:  # agent failure -> retry, then escalate
                last_error = exc
                self.tracer.emit("step_attempt_failed", run.id, step_id=step.id,
                                 agent=step.agent_name, attempt=attempt,
                                 error=f"{type(exc).__name__}: {exc}")
                continue

            # Success: persist any facts the agent wants remembered.
            for key, value in result.facts.items():
                self.store.set_fact(key, value, source_run_id=run.id)
            if result.facts:
                self.tracer.emit("memory_written", run.id, step_id=step.id,
                                 keys=sorted(result.facts))

            # Gate 2: low-confidence / agent-flagged output needs review.
            if result.confidence < self.confidence_threshold or result.risky:
                reason = (
                    f"Step '{step.title}' by '{step.agent_name}' needs review: "
                    f"confidence={result.confidence:.2f} "
                    f"(threshold {self.confidence_threshold:.2f})"
                    + (", flagged risky by agent" if result.risky else "")
                    + "."
                )
                self.store.update_step(
                    step.id, status=StepStatus.AWAITING_REVIEW,
                    output=result.output, confidence=result.confidence,
                )
                pending = self._request_approval(step, reason, auto_approve)
                if pending is not None:
                    return self._pause(run.id, pending, reason)
                self.store.update_step(step.id, status=StepStatus.COMPLETED)
            else:
                self.store.update_step(
                    step.id, status=StepStatus.COMPLETED,
                    output=result.output, confidence=result.confidence,
                )
            self.tracer.emit("step_completed", run.id, step_id=step.id,
                             agent=step.agent_name, confidence=result.confidence)
            prior_outputs[step.capability] = result.output
            return None

        # Gate 3: retries exhausted -> escalate to a human.
        reason = (
            f"Step '{step.title}' by '{step.agent_name}' failed after "
            f"{self.max_retries + 1} attempt(s): {last_error}. "
            "Approve to skip this step and continue, or reject to abort the run."
        )
        self.store.update_step(
            step.id, status=StepStatus.FAILED_AWAITING_APPROVAL,
            error=f"{type(last_error).__name__}: {last_error}",
        )
        self.tracer.emit("step_escalated", run.id, step_id=step.id,
                         agent=step.agent_name, error=str(last_error))
        pending = self._request_approval(step, reason, auto_approve)
        if pending is not None:
            return self._pause(run.id, pending, reason)
        self.store.update_step(step.id, status=StepStatus.SKIPPED)
        self.tracer.emit("step_skipped", run.id, step_id=step.id,
                         agent=step.agent_name, reason="auto-approved skip")
        return None

    def _call_agent(self, agent: Agent, context: AgentContext) -> AgentResult:
        timeout = self.step_timeout_seconds
        if not timeout or timeout <= 0:
            return agent.run(context)
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(agent.run, context)
        try:
            return future.result(timeout=timeout)
        except FutureTimeout as exc:
            # The worker thread cannot be killed safely in Python; it is
            # abandoned (documented limitation) and the step escalates.
            raise TimeoutError(
                f"agent '{agent.name}' exceeded {timeout}s step timeout"
            ) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

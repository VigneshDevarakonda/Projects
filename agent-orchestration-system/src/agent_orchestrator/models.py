"""Core data types shared by the supervisor, agents, and memory store."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RunStatus(str, Enum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"  # risky step, not yet executed
    AWAITING_REVIEW = "awaiting_review"  # executed, low confidence
    FAILED_AWAITING_APPROVAL = "failed_awaiting_approval"  # retries exhausted
    COMPLETED = "completed"
    SKIPPED = "skipped"  # human approved skipping a failed step
    REJECTED = "rejected"
    FAILED = "failed"


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass(frozen=True)
class TaskSpec:
    """One unit of work the supervisor delegates to a specialist agent."""

    title: str
    description: str
    capability: str  # e.g. "research", "analysis", "writing"
    risky: bool = False


@dataclass
class AgentContext:
    """Everything an agent is allowed to see for one step."""

    goal: str
    task: TaskSpec
    prior_outputs: dict[str, str] = field(default_factory=dict)
    facts: dict[str, str] = field(default_factory=dict)
    attempt: int = 1


@dataclass
class AgentResult:
    output: str
    confidence: float = 0.9  # 0.0 .. 1.0; below threshold -> human review
    facts: dict[str, str] = field(default_factory=dict)  # persisted to memory
    risky: bool = False  # agent itself flags its output as needing review

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")


@dataclass
class RunRecord:
    id: int
    goal: str
    status: RunStatus
    result: str | None
    created_at: str
    updated_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepRecord:
    id: int
    run_id: int
    position: int
    agent_name: str
    capability: str
    title: str
    description: str
    status: StepStatus
    risky: bool
    attempts: int
    output: str | None
    confidence: float | None
    error: str | None
    created_at: str
    updated_at: str


@dataclass
class ApprovalRecord:
    id: int
    run_id: int
    step_id: int
    status: ApprovalStatus
    reason: str
    created_at: str
    decided_at: str | None = None
    decision_note: str | None = None


@dataclass
class RunOutcome:
    """Returned by Supervisor.run()/resume() so callers need not query the DB."""

    run_id: int
    status: RunStatus
    result: str | None = None
    pending_approval_id: int | None = None
    pause_reason: str | None = None

    @property
    def paused(self) -> bool:
        return self.status is RunStatus.AWAITING_APPROVAL

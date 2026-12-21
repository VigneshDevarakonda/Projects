"""Persistent memory backed by SQLite (standard library only).

Three kinds of memory, deliberately kept separate:

* **Episodic** - ``runs`` and ``steps``: what was attempted, by which agent,
  with what output / confidence / error. This is also what makes a paused
  run resumable after the process exits.
* **Semantic** - ``facts``: durable key/value facts and preferences that
  agents write during a run and recall on later runs.
* **Audit** - ``approvals`` and ``trace_events``: every human decision and
  every structured trace event, in order.

A single file database keeps the demo zero-config; swapping this class for
Postgres/Redis later only requires keeping the same method surface.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from .models import (
    ApprovalRecord,
    ApprovalStatus,
    RunRecord,
    RunStatus,
    StepRecord,
    StepStatus,
    TaskSpec,
)
from .tracing import utc_now_iso

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    goal TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    position INTEGER NOT NULL,
    agent_name TEXT NOT NULL,
    capability TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    status TEXT NOT NULL,
    risky INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    output TEXT,
    confidence REAL,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(run_id, position)
);
CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    step_id INTEGER NOT NULL REFERENCES steps(id),
    status TEXT NOT NULL,
    reason TEXT NOT NULL,
    decision_note TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT
);
CREATE TABLE IF NOT EXISTS facts (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    source_run_id INTEGER,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trace_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class MemoryStore:
    """Thread-safe-enough SQLite store (one connection, guarded by a lock).

    Agent execution may happen on a worker thread (for timeouts), but all
    writes go through this lock, so the store itself stays consistent.
    """

    def __init__(self, path: str | Path = "agent_memory.db") -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- runs ------------------------------------------------------------
    def create_run(self, goal: str, metadata: dict[str, Any] | None = None) -> int:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO runs (goal, status, metadata, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (goal, RunStatus.RUNNING.value, json.dumps(metadata or {}), now, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_run(
        self, run_id: int, status: RunStatus, result: str | None = None
    ) -> None:
        with self._lock:
            if result is None:
                self._conn.execute(
                    "UPDATE runs SET status=?, updated_at=? WHERE id=?",
                    (status.value, utc_now_iso(), run_id),
                )
            else:
                self._conn.execute(
                    "UPDATE runs SET status=?, result=?, updated_at=? WHERE id=?",
                    (status.value, result, utc_now_iso(), run_id),
                )
            self._conn.commit()

    def get_run(self, run_id: int) -> RunRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM runs WHERE id=?", (run_id,)
            ).fetchone()
        return self._to_run(row) if row else None

    def list_runs(self, limit: int = 20) -> list[RunRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._to_run(r) for r in rows]

    @staticmethod
    def _to_run(row: sqlite3.Row) -> RunRecord:
        return RunRecord(
            id=row["id"],
            goal=row["goal"],
            status=RunStatus(row["status"]),
            result=row["result"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"] or "{}"),
        )

    # -- steps -----------------------------------------------------------
    def add_step(
        self, run_id: int, position: int, agent_name: str, task: TaskSpec
    ) -> int:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO steps (run_id, position, agent_name, capability, title,"
                " description, status, risky, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    position,
                    agent_name,
                    task.capability,
                    task.title,
                    task.description,
                    StepStatus.PENDING.value,
                    int(task.risky),
                    now,
                    now,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_step(self, step_id: int, **fields: Any) -> None:
        allowed = {"status", "attempts", "output", "confidence", "error"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"unknown step fields: {sorted(unknown)}")
        if "status" in fields and isinstance(fields["status"], StepStatus):
            fields["status"] = fields["status"].value
        fields["updated_at"] = utc_now_iso()
        assignments = ", ".join(f"{k}=?" for k in fields)
        with self._lock:
            self._conn.execute(
                f"UPDATE steps SET {assignments} WHERE id=?",
                (*fields.values(), step_id),
            )
            self._conn.commit()

    def list_steps(self, run_id: int) -> list[StepRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM steps WHERE run_id=? ORDER BY position", (run_id,)
            ).fetchall()
        return [self._to_step(r) for r in rows]

    @staticmethod
    def _to_step(row: sqlite3.Row) -> StepRecord:
        return StepRecord(
            id=row["id"],
            run_id=row["run_id"],
            position=row["position"],
            agent_name=row["agent_name"],
            capability=row["capability"],
            title=row["title"],
            description=row["description"],
            status=StepStatus(row["status"]),
            risky=bool(row["risky"]),
            attempts=row["attempts"],
            output=row["output"],
            confidence=row["confidence"],
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # -- approvals -------------------------------------------------------
    def create_approval(self, run_id: int, step_id: int, reason: str) -> int:
        """Create a pending approval, reusing an existing pending one."""
        existing = self.pending_approval_for_step(step_id)
        if existing is not None:
            return existing.id
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO approvals (run_id, step_id, status, reason, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (run_id, step_id, ApprovalStatus.PENDING.value, reason, utc_now_iso()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def pending_approval_for_step(self, step_id: int) -> ApprovalRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE step_id=? AND status=?"
                " ORDER BY id DESC LIMIT 1",
                (step_id, ApprovalStatus.PENDING.value),
            ).fetchone()
        return self._to_approval(row) if row else None

    def latest_approval_for_step(self, step_id: int) -> ApprovalRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE step_id=? ORDER BY id DESC LIMIT 1",
                (step_id,),
            ).fetchone()
        return self._to_approval(row) if row else None

    def get_approval(self, approval_id: int) -> ApprovalRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE id=?", (approval_id,)
            ).fetchone()
        return self._to_approval(row) if row else None

    def list_pending_approvals(self) -> list[ApprovalRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM approvals WHERE status=? ORDER BY id",
                (ApprovalStatus.PENDING.value,),
            ).fetchall()
        return [self._to_approval(r) for r in rows]

    def decide_approval(
        self, approval_id: int, approved: bool, note: str | None = None
    ) -> ApprovalRecord:
        current = self.get_approval(approval_id)
        if current is None:
            raise KeyError(f"approval {approval_id} not found")
        if current.status is not ApprovalStatus.PENDING:
            raise ValueError(
                f"approval {approval_id} already decided: {current.status.value}"
            )
        status = ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
        with self._lock:
            self._conn.execute(
                "UPDATE approvals SET status=?, decision_note=?, decided_at=?"
                " WHERE id=?",
                (status.value, note, utc_now_iso(), approval_id),
            )
            self._conn.commit()
        decided = self.get_approval(approval_id)
        assert decided is not None
        return decided

    @staticmethod
    def _to_approval(row: sqlite3.Row) -> ApprovalRecord:
        return ApprovalRecord(
            id=row["id"],
            run_id=row["run_id"],
            step_id=row["step_id"],
            status=ApprovalStatus(row["status"]),
            reason=row["reason"],
            created_at=row["created_at"],
            decided_at=row["decided_at"],
            decision_note=row["decision_note"],
        )

    # -- facts (semantic memory) ----------------------------------------
    def set_fact(self, key: str, value: str, source_run_id: int | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO facts (key, value, source_run_id, updated_at)"
                " VALUES (?, ?, ?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value,"
                " source_run_id=excluded.source_run_id, updated_at=excluded.updated_at",
                (key, value, source_run_id, utc_now_iso()),
            )
            self._conn.commit()

    def get_fact(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM facts WHERE key=?", (key,)
            ).fetchone()
        return row["value"] if row else None

    def list_facts(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, value FROM facts ORDER BY key"
            ).fetchall()
        return {r["key"]: r["value"] for r in rows}

    # -- trace -----------------------------------------------------------
    def add_trace(self, run_id: int, event_type: str, payload: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO trace_events (run_id, event_type, payload, created_at)"
                " VALUES (?, ?, ?, ?)",
                (run_id, event_type, json.dumps(payload, default=str), utc_now_iso()),
            )
            self._conn.commit()

    def list_trace(self, run_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload FROM trace_events WHERE run_id=? ORDER BY id",
                (run_id,),
            ).fetchall()
        return [json.loads(r["payload"]) for r in rows]

"""Structured (JSON) tracing for every orchestration event.

Events are always persisted to SQLite via the memory store; optionally they
are also emitted as one JSON object per line to a stream, which makes them
easy to pipe into `jq`, a log collector, or a test assertion.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from typing import Any, TextIO


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Tracer:
    def __init__(self, stream: TextIO | None = None, store: Any | None = None) -> None:
        self._stream = stream
        self._store = store
        self.events: list[dict[str, Any]] = []

    def emit(self, event_type: str, run_id: int | None = None, **payload: Any) -> dict[str, Any]:
        event: dict[str, Any] = {
            "ts": utc_now_iso(),
            "event": event_type,
            "run_id": run_id,
            **payload,
        }
        self.events.append(event)
        if self._store is not None and run_id is not None:
            self._store.add_trace(run_id, event_type, event)
        if self._stream is not None:
            self._stream.write(json.dumps(event, default=str) + "\n")
            self._stream.flush()
        return event


def stdout_tracer(store: Any | None = None) -> Tracer:
    return Tracer(stream=sys.stdout, store=store)

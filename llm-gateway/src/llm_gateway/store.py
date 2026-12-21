"""SQLite usage/cost ledger. One row per gateway request (success or
failure); spend is the sum of successful rows, so budgets survive restarts."""
from __future__ import annotations

import sqlite3
import threading
import time

_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    api_key_id TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    provider TEXT,
    provider_model TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL,            -- 'success' | 'error'
    latency_ms REAL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_usage_key_ts ON usage(api_key_id, ts);
"""


class UsageStore:
    def __init__(self, path: str = ":memory:") -> None:
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def record(
        self, *, api_key_id: str, requested_model: str, provider: str | None,
        provider_model: str | None, prompt_tokens: int, completion_tokens: int,
        cost_usd: float, status: str, latency_ms: float | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO usage (ts, api_key_id, requested_model, provider,"
                " provider_model, prompt_tokens, completion_tokens, cost_usd,"
                " status, latency_ms, error) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), api_key_id, requested_model, provider, provider_model,
                 prompt_tokens, completion_tokens, cost_usd, status, latency_ms, error),
            )
            self._conn.commit()

    def spend_usd(self, api_key_id: str) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) AS total FROM usage"
                " WHERE api_key_id = ? AND status = 'success'",
                (api_key_id,),
            ).fetchone()
        return float(row["total"])

    def summary(self, api_key_id: str | None = None) -> dict:
        where = "WHERE api_key_id = ?" if api_key_id else ""
        params: tuple = (api_key_id,) if api_key_id else ()
        with self._lock:
            totals = self._conn.execute(
                f"SELECT COUNT(*) AS requests,"
                f" SUM(status = 'success') AS successes,"
                f" COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,"
                f" COALESCE(SUM(completion_tokens), 0) AS completion_tokens,"
                f" COALESCE(SUM(cost_usd), 0) AS cost_usd"
                f" FROM usage {where}",
                params,
            ).fetchone()
            by_provider = self._conn.execute(
                f"SELECT provider, COUNT(*) AS requests,"
                f" COALESCE(SUM(cost_usd), 0) AS cost_usd"
                f" FROM usage {where} GROUP BY provider ORDER BY requests DESC",
                params,
            ).fetchall()
        return {
            "requests": totals["requests"],
            "successes": totals["successes"] or 0,
            "prompt_tokens": totals["prompt_tokens"],
            "completion_tokens": totals["completion_tokens"],
            "cost_usd": round(float(totals["cost_usd"]), 6),
            "by_provider": [
                {"provider": r["provider"], "requests": r["requests"],
                 "cost_usd": round(float(r["cost_usd"]), 6)}
                for r in by_provider
            ],
        }

    def recent(self, limit: int = 20, api_key_id: str | None = None) -> list[dict]:
        where = "WHERE api_key_id = ?" if api_key_id else ""
        params: tuple = ((api_key_id, limit) if api_key_id else (limit,))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM usage {where} ORDER BY id DESC LIMIT ?", params
            ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

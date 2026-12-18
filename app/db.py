"""
SQLite Persistence & Per-Agent Budget Guard Module.

Responsibilities:
  1. Persist every gateway request (tokens, cost, latency, cache hit, fallback,
     guardrail action, routing decision, errors) to SQLite for observability.
  2. Enforce Per-Agent Budget Caps (`x-agent-id` / `x-session-id`) BEFORE
     forwarding requests to LLMs—protecting against runaway agentic loops!
  3. Serve aggregated metrics & recent logs to `GET /metrics`, `GET /logs`,
     and the Streamlit dashboard.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.logging_config import get_logger

logger = get_logger("db")


@dataclass
class BudgetStatus:
    """Result of checking an agent's accumulated spend against its cap."""

    agent_id: str
    spent_usd: float
    budget_limit_usd: float
    remaining_usd: float
    exceeded: bool


@dataclass
class RequestLogRecord:
    """Single row written to the `request_logs` table."""

    request_id: str
    agent_id: str
    session_id: str
    requested_model: str
    resolved_tier: str
    actual_model: str
    provider: str
    routing_reason: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    estimated_savings_usd: float
    latency_ms: float
    cache_hit: bool
    fallback_used: bool
    guardrail_action: str
    pii_redacted_count: int
    status: str  # "success" | "blocked_guardrail" | "blocked_budget" | "error"
    error_message: str | None = None


class GatewayDatabase:
    """Thread-safe SQLite store for request audit logs and per-agent spend tracking."""

    def __init__(self, db_path: str | Path = "./gateway_logs.db") -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        """Create tables and indexes idempotently on startup."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    resolved_tier TEXT NOT NULL,
                    actual_model TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    routing_reason TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    estimated_savings_usd REAL NOT NULL DEFAULT 0.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    guardrail_action TEXT NOT NULL DEFAULT 'passed',
                    pii_redacted_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'success',
                    error_message TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_logs_agent ON request_logs(agent_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON request_logs(timestamp DESC)"
            )
            conn.commit()
        logger.debug("SQLite schema initialized | db_path=%s", self.db_path)

    def log_request(self, record: RequestLogRecord) -> None:
        """Insert a completed or blocked request record into SQLite."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO request_logs (
                    request_id, timestamp, agent_id, session_id,
                    requested_model, resolved_tier, actual_model, provider, routing_reason,
                    prompt_tokens, completion_tokens, total_tokens,
                    cost_usd, estimated_savings_usd, latency_ms,
                    cache_hit, fallback_used, guardrail_action, pii_redacted_count,
                    status, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.request_id,
                    now_iso,
                    record.agent_id,
                    record.session_id,
                    record.requested_model,
                    record.resolved_tier,
                    record.actual_model,
                    record.provider,
                    record.routing_reason,
                    record.prompt_tokens,
                    record.completion_tokens,
                    record.total_tokens,
                    round(record.cost_usd, 8),
                    round(record.estimated_savings_usd, 8),
                    round(record.latency_ms, 2),
                    1 if record.cache_hit else 0,
                    1 if record.fallback_used else 0,
                    record.guardrail_action,
                    record.pii_redacted_count,
                    record.status,
                    record.error_message,
                ),
            )
            conn.commit()
        logger.debug(
            "Logged request | status=%s | agent=%s | model=%s | tokens=%d | cost=$%.6f | latency=%.1fms",
            record.status,
            record.agent_id,
            record.actual_model,
            record.total_tokens,
            record.cost_usd,
            record.latency_ms,
        )

    def get_agent_spend(self, agent_id: str) -> float:
        """Sum total USD spent by a specific agent across successful calls."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM request_logs WHERE agent_id = ?",
                (agent_id,),
            ).fetchone()
            return float(row["total"]) if row else 0.0

    def check_budget(self, agent_id: str, budget_limit_usd: float) -> BudgetStatus:
        """
        Check whether `agent_id` has exceeded its allowed USD budget cap.

        Note: If `budget_limit_usd <= 0`, any call is immediately blocked (useful
        for instantly demonstrating budget enforcement even on $0 local models!).
        """
        spent = self.get_agent_spend(agent_id)
        remaining = max(0.0, budget_limit_usd - spent)
        exceeded = (budget_limit_usd <= 0.0) or (spent >= budget_limit_usd)

        logger.debug(
            "Budget check | agent=%s | spent=$%.6f | limit=$%.6f | exceeded=%s",
            agent_id,
            spent,
            budget_limit_usd,
            exceeded,
        )
        return BudgetStatus(
            agent_id=agent_id,
            spent_usd=round(spent, 6),
            budget_limit_usd=round(budget_limit_usd, 6),
            remaining_usd=round(remaining, 6),
            exceeded=exceeded,
        )

    def reset_agent_logs(self, agent_id: str) -> int:
        """Clear logged spend for a specific agent (handy for live budget demos)."""
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM request_logs WHERE agent_id = ?",
                (agent_id,),
            )
            conn.commit()
            deleted = cursor.rowcount
        logger.debug("Reset logs for agent=%s | rows_deleted=%d", agent_id, deleted)
        return deleted

    def get_recent_logs(self, limit: int = 50, agent_id: str | None = None) -> list[dict[str, Any]]:
        """Fetch most recent request logs for debugging & dashboard display."""
        with self._lock, self._connect() as conn:
            if agent_id:
                rows = conn.execute(
                    "SELECT * FROM request_logs WHERE agent_id = ? ORDER BY id DESC LIMIT ?",
                    (agent_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM request_logs ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_metrics(self) -> dict[str, Any]:
        """Compute high-level KPIs plus per-model and per-agent breakdowns."""
        with self._lock, self._connect() as conn:
            summary = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    COALESCE(SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END), 0) AS successful_requests,
                    COALESCE(SUM(CASE WHEN status = 'blocked_guardrail' THEN 1 ELSE 0 END), 0) AS guardrail_blocks,
                    COALESCE(SUM(CASE WHEN status = 'blocked_budget' THEN 1 ELSE 0 END), 0) AS budget_blocks,
                    COALESCE(SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END), 0) AS error_requests,
                    COALESCE(SUM(cache_hit), 0) AS cache_hits,
                    COALESCE(SUM(fallback_used), 0) AS fallback_count,
                    COALESCE(SUM(pii_redacted_count), 0) AS total_pii_redactions,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(SUM(estimated_savings_usd), 0.0) AS total_savings_usd,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
                FROM request_logs
                """
            ).fetchone()

            by_model = conn.execute(
                """
                SELECT
                    actual_model,
                    provider,
                    COUNT(*) AS requests,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
                FROM request_logs
                WHERE status = 'success'
                GROUP BY actual_model, provider
                ORDER BY requests DESC
                """
            ).fetchall()

            by_agent = conn.execute(
                """
                SELECT
                    agent_id,
                    COUNT(*) AS requests,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                    COALESCE(SUM(cache_hit), 0) AS cache_hits,
                    COALESCE(SUM(CASE WHEN status = 'blocked_budget' THEN 1 ELSE 0 END), 0) AS budget_blocks
                FROM request_logs
                GROUP BY agent_id
                ORDER BY cost_usd DESC, requests DESC
                """
            ).fetchall()

        s = dict(summary) if summary else {}
        success_count = s.get("successful_requests", 0) or 0
        cache_hit_rate = (
            round((s.get("cache_hits", 0) / success_count) * 100.0, 2)
            if success_count > 0
            else 0.0
        )
        fallback_rate = (
            round((s.get("fallback_count", 0) / success_count) * 100.0, 2)
            if success_count > 0
            else 0.0
        )

        return {
            "summary": {
                **s,
                "total_cost_usd": round(float(s.get("total_cost_usd", 0.0)), 6),
                "total_savings_usd": round(float(s.get("total_savings_usd", 0.0)), 6),
                "avg_latency_ms": round(float(s.get("avg_latency_ms", 0.0)), 2),
                "cache_hit_rate_pct": cache_hit_rate,
                "fallback_rate_pct": fallback_rate,
            },
            "by_model": [dict(r) for r in by_model],
            "by_agent": [dict(r) for r in by_agent],
        }

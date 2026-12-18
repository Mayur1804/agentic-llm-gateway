"""Unit tests for Exact-Match TTL Cache and SQLite Per-Agent Budget Guard."""

import time

from app.cache import ResponseCache
from app.db import GatewayDatabase, RequestLogRecord


def test_cache_set_get_and_ttl_expiry():
    cache = ResponseCache(enabled=True, ttl_seconds=1, max_entries=10, max_temperature=0.7)
    key = cache.build_key(
        resolved_tier="fast-tier",
        messages=[{"role": "user", "content": "ping"}],
        temperature=0.2,
        max_tokens=32,
        tools=None,
    )

    assert cache.get(key) is None
    cache.set(
        key=key,
        response_payload={"choices": [{"message": {"content": "pong"}}]},
        original_cost_usd=0.00042,
        actual_model="groq/llama-3.1-8b-instant",
        provider="groq",
    )

    hit = cache.get(key)
    assert hit is not None
    assert hit.response_payload["choices"][0]["message"]["content"] == "pong"
    assert hit.original_cost_usd == 0.00042
    assert hit.hit_count == 1

    # Wait for TTL expiry
    time.sleep(1.1)
    assert cache.get(key) is None


def test_cache_skips_high_temperature_and_streaming():
    cache = ResponseCache(enabled=True, ttl_seconds=60, max_temperature=0.7)
    assert cache.is_cacheable(temperature=0.2, stream=False, bypass=False) is True
    assert cache.is_cacheable(temperature=0.9, stream=False, bypass=False) is False
    assert cache.is_cacheable(temperature=0.2, stream=True, bypass=False) is False
    assert cache.is_cacheable(temperature=0.2, stream=False, bypass=True) is False


def test_sqlite_logging_metrics_and_budget_guard(tmp_path):
    db = GatewayDatabase(tmp_path / "test_gateway.db")

    # Initially spend is $0 -> within $0.05 cap
    b0 = db.check_budget("agent-alpha", 0.05)
    assert b0.exceeded is False
    assert b0.spent_usd == 0.0

    # Log a request costing $0.06
    db.log_request(
        RequestLogRecord(
            request_id="gw-test-1",
            agent_id="agent-alpha",
            session_id="sess-1",
            requested_model="auto",
            resolved_tier="fast-tier",
            actual_model="openai/gpt-5-nano",
            provider="openai",
            routing_reason="score=0 -> fast-tier",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            cost_usd=0.06,
            estimated_savings_usd=0.0,
            latency_ms=210.5,
            cache_hit=False,
            fallback_used=False,
            guardrail_action="passed",
            pii_redacted_count=0,
            status="success",
        )
    )

    # Now agent-alpha exceeds $0.05 cap
    b1 = db.check_budget("agent-alpha", 0.05)
    assert b1.exceeded is True
    assert b1.spent_usd == 0.06

    # Different agent is unaffected
    b_other = db.check_budget("agent-beta", 0.05)
    assert b_other.exceeded is False

    # Metrics aggregation reflects the logged row
    metrics = db.get_metrics()
    assert metrics["summary"]["total_requests"] == 1
    assert metrics["summary"]["total_cost_usd"] == 0.06
    assert len(metrics["by_agent"]) == 1

    # Resetting agent logs restores budget
    assert db.reset_agent_logs("agent-alpha") == 1
    assert db.check_budget("agent-alpha", 0.05).exceeded is False

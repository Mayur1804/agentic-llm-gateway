"""
Opt-In Minimal Live Cloud Provider Verification Suite (Groq + OpenAI).

Skipped by default so standard `pytest` runs cost $0.
Run explicitly for final cloud verification:
    RUN_LIVE_TESTS=1 pytest -v -s tests/test_live_providers.py

Uses tiny `max_tokens=20` prompts on the cheapest verified models so the entire
live verification costs well under $0.001 total!
"""

from __future__ import annotations

import os
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.config import load_config
from app.main import create_app

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Set RUN_LIVE_TESTS=1 to run minimal live cloud smoke tests (Groq + OpenAI).",
)


@pytest.fixture(scope="module")
def hybrid_client(tmp_path_factory):
    tmp_db = tmp_path_factory.mktemp("gw_live") / "live_logs.db"
    cfg = replace(
        load_config(),
        gateway_mode="hybrid",
        database_path=str(tmp_db),
        log_level="DEBUG",
    )
    app = create_app(config=cfg)
    with TestClient(app) as client:
        yield client


def test_live_groq_provider_and_cache_savings(hybrid_client: TestClient):
    hybrid_client.post("/admin/reset-cache")

    r1 = hybrid_client.post(
        "/v1/chat/completions",
        headers={"x-agent-id": "live-smoke-agent", "x-session-id": "live-1"},
        json={
            "model": "groq-tier",
            "messages": [{"role": "user", "content": "Reply with one word: GroqOK"}],
            "max_tokens": 20,
            "temperature": 0.0,
        },
    )
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    meta1 = d1["gateway_metadata"]
    assert meta1["provider"] == "groq"
    assert meta1["cache_hit"] is False
    assert meta1["cost_usd"] > 0.0
    print(f"\n[LIVE GROQ MISS] model={meta1['actual_model']} latency={meta1['latency_ms']}ms cost=${meta1['cost_usd']:.6f}")

    # Repeat identical request -> should hit cache with $0 cost & recorded savings
    r2 = hybrid_client.post(
        "/v1/chat/completions",
        headers={"x-agent-id": "live-smoke-agent", "x-session-id": "live-1"},
        json={
            "model": "groq-tier",
            "messages": [{"role": "user", "content": "Reply with one word: GroqOK"}],
            "max_tokens": 20,
            "temperature": 0.0,
        },
    )
    assert r2.status_code == 200
    meta2 = r2.json()["gateway_metadata"]
    assert meta2["cache_hit"] is True
    assert meta2["cost_usd"] == 0.0
    assert meta2["estimated_savings_usd"] == meta1["cost_usd"]
    print(f"[LIVE GROQ HIT ] latency={meta2['latency_ms']}ms saved=${meta2['estimated_savings_usd']:.6f}")


def test_live_openai_provider_and_cost_tracking(hybrid_client: TestClient):
    r = hybrid_client.post(
        "/v1/chat/completions",
        headers={"x-agent-id": "live-smoke-agent", "x-session-id": "live-2"},
        json={
            "model": "openai-tier",
            "messages": [{"role": "user", "content": "Reply with one word: OpenAIOK"}],
            "max_tokens": 20,
            "temperature": 0.0,
        },
    )
    assert r.status_code == 200, r.text
    meta = r.json()["gateway_metadata"]
    assert meta["provider"] == "openai"
    assert meta["cost_usd"] > 0.0
    print(f"\n[LIVE OPENAI    ] model={meta['actual_model']} latency={meta['latency_ms']}ms cost=${meta['cost_usd']:.6f}")


def test_live_cross_provider_fallback_groq_to_openai(hybrid_client: TestClient):
    # Simulate Groq failure -> gateway automatically falls back to openai-tier!
    r = hybrid_client.post(
        "/v1/chat/completions",
        headers={
            "x-agent-id": "live-smoke-agent",
            "x-session-id": "live-3",
            "x-simulate-failure": "true",
        },
        json={
            "model": "groq-tier",
            "messages": [{"role": "user", "content": "Reply with one word: FallbackOK"}],
            "max_tokens": 20,
            "temperature": 0.0,
        },
    )
    assert r.status_code == 200, r.text
    meta = r.json()["gateway_metadata"]
    assert meta["fallback_used"] is True
    assert meta["provider"] == "openai"
    print(f"\n[LIVE FALLBACK  ] requested=groq-tier -> served by provider={meta['provider']} model={meta['actual_model']}")

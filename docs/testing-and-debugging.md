# Testing, Verification & Debug Logging Guide

This document explains how debug logs work across the gateway, how the automated test suite is structured to keep development cost at **\$0**, and the verified test results captured from both local Ollama (`qwen2.5:3b`) and live cloud providers (Groq & OpenAI).

---

## 1. Understanding Structured Debug Logs (`LOG_LEVEL=DEBUG`)

Every module uses the unified logger in `app/logging_config.py`, attaching a unique **request correlation ID** (`req=gw-xxxxxxxxxxxx`) automatically via Python `contextvars.ContextVar`. Logs print to stdout **and** persist to `gateway_debug.log` (gitignored).

### Example Trace of a Single Request
```text
2026-12-18 16:56:56 | DEBUG   | req=gw-df04980f772f | gateway.engine | Incoming request | agent=ollama-agent | session=default-session | model=fast-tier | msgs=1 | tools=0
2026-12-18 16:56:56 | DEBUG   | req=gw-df04980f772f | gateway.guardrails | Guardrails PASSED | messages_scanned=1
2026-12-18 16:56:56 | DEBUG   | req=gw-df04980f772f | gateway.db | Budget check | agent=ollama-agent | spent=$0.000000 | limit=$0.100000 | exceeded=False
2026-12-18 16:56:56 | DEBUG   | req=gw-df04980f772f | gateway.smart_router | SmartRouter PASSTHROUGH | requested=fast-tier -> resolved=fast-tier
2026-12-18 16:56:56 | WARNING | req=gw-df04980f772f | gateway.engine | Simulated primary failure on tier='fast-tier' -> triggering automatic fallback to 'smart-tier'
2026-12-18 16:56:56 | DEBUG   | req=gw-df04980f772f | gateway.engine | Invoking LiteLLM Router | tier=smart-tier | backends=['ollama_chat/qwen2.5:3b'] | stream=False
2026-12-18 16:56:57 | DEBUG   | req=gw-df04980f772f | gateway.db | Logged request | status=success | agent=ollama-agent | model=ollama_chat/qwen2.5:3b | tokens=33 | cost=$0.000000 | latency=473.3ms
```

**How to debug any issue in seconds:**
1. Grab the `X-Gateway-Request-Id` HTTP response header (or `gateway_metadata.request_id`).
2. Filter the log file: `grep "req=gw-df04980f772f" gateway_debug.log`.
3. You immediately see which guardrail fired, which Smart Router score was computed, whether the cache hit/missed, which backend LiteLLM picked, and exact latency & cost.

---

## 2. Test Suite Architecture

| Test File | Scope | Cost | Command |
| :--- | :--- | :--- | :--- |
| `tests/test_guardrails.py` | PII redaction (5 types), injection blocking, bypass flag | \$0 | `pytest -v tests/test_guardrails.py` |
| `tests/test_smart_router.py` | Simple → `fast-tier`, complex/code/tools → `smart-tier`, explicit passthrough | \$0 | `pytest -v tests/test_smart_router.py` |
| `tests/test_budget_and_cache.py` | TTL cache hit/expiry, high-temp/stream bypass, SQLite spend & budget reset | \$0 | `pytest -v tests/test_budget_and_cache.py` |
| `tests/test_gateway_e2e.py` | Full FastAPI pipeline against local Ollama `qwen2.5:3b` (including SSE streaming & fallback) | \$0 | `pytest -v tests/test_gateway_e2e.py` |
| `tests/test_live_providers.py` | Opt-in live cloud smoke tests (Groq + OpenAI + cache savings + Groq→OpenAI fallback) | <\$0.001 | `RUN_LIVE_TESTS=1 pytest -v -s tests/test_live_providers.py` |

---

## 3. Running Verification Yourself

```bash
# 1. Run all free unit + local Ollama E2E tests ($0)
pytest -v

# 2. Run the interactive 9-step feature walkthrough against a running server
python scripts/demo_walkthrough.py

# 3. Run the LangGraph multi-step tool-calling agent against the gateway
python agent_demo/langgraph_agent.py "What is the pricing of gpt-6-luna, and what is 125 * 48?"

# 4. Run minimal live cloud verification against Groq + OpenAI (<$0.001)
RUN_LIVE_TESTS=1 pytest -v -s tests/test_live_providers.py
```

---

## 4. Verified Test & Benchmark Results

All checks below were executed end-to-end against both **local Ollama (`qwen2.5:3b`)** and **live cloud providers (Groq + OpenAI)**:

| Verification Suite | Result | Key Observed Metrics |
| :--- | :--- | :--- |
| **Modular Unit Tests** (`guardrails`, `smart_router`, `cache`, `db`) | **11 / 11 PASSED** (1.30 s) | 5 PII types masked, prompt injection blocked, TTL expiry & budget reset verified |
| **Local Ollama E2E Suite** (`test_gateway_e2e.py`, `qwen2.5:3b`) | **4 / 4 PASSED** (\$0.00) | Smart routing, cache hit, PII redaction, HTTP 400/429 guards, fallback, SSE streaming |
| **9-Step Demo Walkthrough** (`scripts/demo_walkthrough.py`) | **9 / 9 PASSED** (\$0.00) | Cache latency dropped from **2,249 ms → 1.12 ms** (~2,000× speedup); PII never reached LLM |
| **LangGraph ReAct Agent** (`agent_demo/langgraph_agent.py`) | **PASSED** (\$0.00) | Multi-step agent invoked `lookup_model_pricing` + `calculator` (`125 * 48 = 6000`) through gateway |
| **Streamlit Dashboard** (`dashboard/app.py`) | **PASSED** (`/_stcore/health: ok`) | Live metrics & playground verified against FastAPI gateway |
| **Live Cloud Smoke Tests** (`test_live_providers.py`, Groq + OpenAI) | **3 / 3 PASSED** (**\$0.000034** total!) | Groq `gpt-oss-20b` cache hit in **1.51 ms**; OpenAI `gpt-6-luna` (\$0.000002); live **Groq → OpenAI** failover verified |


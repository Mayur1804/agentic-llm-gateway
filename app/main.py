"""
FastAPI HTTP Server for the Agentic LLM Gateway.

Exposes OpenAI-compatible endpoints plus observability & admin endpoints:
  - POST /v1/chat/completions  (drop-in compatible with OpenAI SDK, LangChain, LangGraph)
  - GET  /v1/models            (lists active gateway tiers & backends)
  - GET  /health               (service health + active provider summary)
  - GET  /metrics              (cost, latency, cache hit rate, fallback & per-agent KPIs)
  - GET  /logs                 (recent structured request audit logs)
  - POST /admin/reset-cache    (clears response cache for live testing/demos)
  - POST /admin/reset-budget/{agent_id} (clears recorded spend for an agent)
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import GatewayConfig, load_config
from app.gateway import (
    AgentBudgetExceededError,
    GuardrailBlockedError,
    LLMGatewayEngine,
)
from app.logging_config import get_logger, setup_logging
from app.schemas import ChatCompletionRequest

logger = get_logger("api")


def create_app(config: GatewayConfig | None = None) -> FastAPI:
    """
    Factory function creating a configured FastAPI gateway instance.

    Using a factory makes unit & integration testing super clean because tests
    can inject a temporary SQLite DB or `GATEWAY_MODE=local` config directly.
    """
    cfg = config or load_config()
    setup_logging(level=cfg.log_level, log_file="gateway_debug.log")
    engine = LLMGatewayEngine(config=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info(
            "Agentic LLM Gateway started | mode=%s | active_tiers=%s",
            cfg.gateway_mode,
            list(engine.active_tiers.keys()),
        )
        yield
        logger.info("Agentic LLM Gateway shutting down")

    app = FastAPI(
        title="Agentic LLM Gateway",
        description=(
            "OpenAI-compatible LLM Gateway built with LiteLLM + FastAPI featuring "
            "Smart Routing, Load Balancing, Automatic Fallbacks, Caching, Cost Tracking, "
            "Input Guardrails, and Per-Agent Budget Protection."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # Expose engine & config on app.state for clean test inspection
    app.state.config = cfg
    app.state.engine = engine

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        """Health check returning active providers, tiers, and cache stats."""
        return {
            "status": "ok",
            "mode": cfg.gateway_mode,
            "active_cloud_providers": cfg.active_cloud_providers(),
            "ollama_api_base": cfg.ollama_api_base,
            "active_tiers": engine.active_tiers,
            "cache_entries": engine.cache.size(),
            "guardrails_enabled": cfg.guardrails_enabled,
            "budgets_enabled": cfg.budgets_enabled,
            "default_agent_budget_usd": cfg.default_agent_budget_usd,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        """OpenAI-compatible model catalog endpoint."""
        return {
            "object": "list",
            "data": engine.available_models(),
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        response: Response,
        x_agent_id: str = Header(default="default-agent"),
        x_session_id: str = Header(default="default-session"),
        x_agent_budget_usd: float | None = Header(default=None),
        x_bypass_cache: bool = Header(default=False),
        x_bypass_guardrails: bool = Header(default=False),
        x_simulate_failure: bool = Header(default=False),
    ) -> Any:
        """
        OpenAI-compatible chat completion endpoint.

        Supports standard OpenAI payloads (`model`, `messages`, `tools`, `stream`)
        plus optional gateway control headers:
          - `x-agent-id`          : Attributes cost & budget enforcement to an agent
          - `x-session-id`        : Groups multi-step agent runs in logs
          - `x-agent-budget-usd`  : Per-request override of the agent's USD spend cap
          - `x-bypass-cache`      : Forces a fresh upstream LLM call
          - `x-bypass-guardrails` : Disables input guardrails for A/B comparison
          - `x-simulate-failure`  : Simulates primary provider outage to test fallback
        """
        raw_messages = [m.model_dump(exclude_none=True) for m in body.messages]

        try:
            if body.stream:
                stream_gen, meta = await engine.stream_chat_completions(
                    requested_model=body.model,
                    messages=raw_messages,
                    temperature=body.temperature,
                    max_tokens=body.max_tokens,
                    tools=body.tools,
                    tool_choice=body.tool_choice,
                    agent_id=x_agent_id,
                    session_id=x_session_id,
                    budget_override_usd=x_agent_budget_usd,
                    bypass_guardrails=x_bypass_guardrails,
                    simulate_failure=x_simulate_failure,
                )
                return StreamingResponse(
                    stream_gen,
                    media_type="text/event-stream",
                    headers={
                        "X-Gateway-Request-Id": meta["request_id"],
                        "X-Gateway-Resolved-Tier": meta["resolved_tier"],
                        "X-Gateway-Fallback-Used": str(meta["fallback_used"]).lower(),
                        "X-Gateway-PII-Redacted": str(meta["pii_redacted_count"]),
                    },
                )

            result = await engine.chat_completions(
                requested_model=body.model,
                messages=raw_messages,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                tools=body.tools,
                tool_choice=body.tool_choice,
                agent_id=x_agent_id,
                session_id=x_session_id,
                budget_override_usd=x_agent_budget_usd,
                bypass_cache=x_bypass_cache,
                bypass_guardrails=x_bypass_guardrails,
                simulate_failure=x_simulate_failure,
            )

            meta = result.metadata
            # Attach observability headers (clients can inspect without parsing extra body keys)
            response.headers["X-Gateway-Request-Id"] = str(meta["request_id"])
            response.headers["X-Gateway-Resolved-Tier"] = str(meta["resolved_tier"])
            response.headers["X-Gateway-Model-Used"] = str(meta["actual_model"])
            response.headers["X-Gateway-Provider"] = str(meta["provider"])
            response.headers["X-Gateway-Cache-Hit"] = str(meta["cache_hit"]).lower()
            response.headers["X-Gateway-Fallback-Used"] = str(meta["fallback_used"]).lower()
            response.headers["X-Gateway-PII-Redacted"] = str(meta["pii_redacted_count"])
            response.headers["X-Gateway-Cost-USD"] = f"{meta['cost_usd']:.6f}"
            response.headers["X-Gateway-Latency-Ms"] = f"{meta['latency_ms']:.2f}"

            return result.response_payload

        except GuardrailBlockedError as exc:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": str(exc),
                        "type": "guardrail_blocked",
                        "code": exc.rule or "policy_violation",
                    }
                },
            )
        except AgentBudgetExceededError as exc:
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "message": str(exc),
                        "type": "agent_budget_exceeded",
                        "code": "budget_limit_reached",
                        "agent_id": exc.agent_id,
                        "spent_usd": exc.spent_usd,
                        "budget_limit_usd": exc.limit_usd,
                    }
                },
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail={
                    "message": f"Upstream LLM provider error: {exc}",
                    "type": "upstream_provider_error",
                },
            ) from exc

    @app.get("/metrics")
    async def get_metrics() -> dict[str, Any]:
        """Return aggregated gateway KPIs, per-model usage, and per-agent spend."""
        metrics = engine.db.get_metrics()
        metrics["cache_entries"] = engine.cache.size()
        metrics["active_tiers"] = engine.active_tiers
        return metrics

    @app.get("/logs")
    async def get_logs(
        limit: int = Query(default=50, ge=1, le=500),
        agent_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        """Return recent request logs for debugging and dashboard inspection."""
        return {
            "logs": engine.db.get_recent_logs(limit=limit, agent_id=agent_id),
        }

    @app.post("/admin/reset-cache")
    async def reset_cache() -> dict[str, Any]:
        """Clear all entries from the response cache."""
        evicted = engine.cache.clear()
        return {"status": "ok", "evicted_entries": evicted}

    @app.post("/admin/reset-budget/{agent_id}")
    async def reset_budget(agent_id: str) -> dict[str, Any]:
        """Clear logged spend for a specific agent ID."""
        deleted = engine.db.reset_agent_logs(agent_id)
        return {"status": "ok", "agent_id": agent_id, "rows_deleted": deleted}

    return app


# Default ASGI application instance for `uvicorn app.main:app --reload`
app = create_app()

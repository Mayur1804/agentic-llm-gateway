"""
Core LLM Gateway Engine (Powered by LiteLLM Router).

Wraps `litellm.Router` to provide:
  - Unified OpenAI-compatible interface across Ollama, Groq, OpenAI, and Gemini
  - Load balancing across multiple deployments within the same tier
  - Automatic retries and cross-provider fallbacks on 429 / 5xx / timeout
  - Chaos / failover simulation (`simulate_failure=True`) for live demos & tests
  - Accurate USD cost calculation (LiteLLM pricing + custom 2026 fallback table)
  - Both non-streaming and SSE streaming (`stream=True`) support
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncGenerator

import litellm
from litellm import Router

from app.cache import ResponseCache
from app.config import GatewayConfig
from app.db import GatewayDatabase, RequestLogRecord
from app.guardrails import GuardrailResult, InputGuardrails
from app.logging_config import get_logger, request_id_ctx
from app.smart_router import RoutingDecision, SmartRouter

logger = get_logger("engine")

# Suppress verbose LiteLLM telemetry / debug banners so our structured gateway logs stay clean
litellm.suppress_debug_info = True
litellm.telemetry = False
litellm.drop_params = True  # Safely drop provider-unsupported params during cross-provider fallback


class GuardrailBlockedError(Exception):
    """Raised when input guardrails reject a prompt (HTTP 400)."""

    def __init__(self, message: str, rule: str | None = None) -> None:
        super().__init__(message)
        self.rule = rule


class AgentBudgetExceededError(Exception):
    """Raised when an agent has exhausted its configured USD spend cap (HTTP 429)."""

    def __init__(self, agent_id: str, spent_usd: float, limit_usd: float) -> None:
        super().__init__(
            f"Agent '{agent_id}' exceeded budget cap: spent ${spent_usd:.6f} >= limit ${limit_usd:.6f}"
        )
        self.agent_id = agent_id
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd


@dataclass
class ExecutionResult:
    """Complete result returned by `LLMGatewayEngine.chat_completions()`."""

    response_payload: dict[str, Any]
    metadata: dict[str, Any]


class LLMGatewayEngine:
    """
    Orchestrates the full LLM Gateway request pipeline:
      1. Input Guardrails (PII redaction + prompt-injection blocking)
      2. Per-Agent Budget Guard (prevents runaway agentic loops)
      3. Smart Router (`model="auto"` -> `fast-tier` vs `smart-tier`)
      4. Exact-Match TTL Cache lookup (instant $0 response on cache hit)
      5. LiteLLM Router invocation (load balancing, retries, automatic fallbacks)
      6. Cost & Token calculation + Cache population + SQLite audit logging
    """

    def __init__(
        self,
        config: GatewayConfig,
        db: GatewayDatabase | None = None,
        cache: ResponseCache | None = None,
        guardrails: InputGuardrails | None = None,
        smart_router: SmartRouter | None = None,
    ) -> None:
        self.config = config
        self.db = db or GatewayDatabase(config.database_path)
        self.cache = cache or ResponseCache(
            enabled=config.cache_enabled,
            ttl_seconds=config.cache_ttl_seconds,
            max_entries=config.cache_max_entries,
            max_temperature=config.cache_max_temperature,
        )
        self.guardrails = guardrails or InputGuardrails(
            enabled=config.guardrails_enabled,
            redact_pii=config.redact_pii,
            block_prompt_injection=config.block_prompt_injection,
        )
        self.smart_router = smart_router or SmartRouter(
            complexity_threshold=config.complexity_threshold,
            long_prompt_chars=config.long_prompt_chars,
            complex_keywords=config.complex_keywords,
        )

        self.model_list: list[dict[str, Any]] = []
        self.active_tiers: dict[str, list[str]] = {}
        self.router: Router = self._build_router()

    def _build_router(self) -> Router:
        """
        Dynamically construct `litellm.Router` deployments from `config.yaml` + `.env`.

        Only providers with configured credentials (or local Ollama) are added,
        so missing optional keys (like GEMINI_API_KEY before you add it) never
        cause startup failures.
        """
        mode = self.config.gateway_mode
        providers_cfg = self.config.providers
        deployments: list[dict[str, Any]] = []

        def add_deployment(tier_name: str, litellm_model: str, extra_params: dict[str, Any]) -> None:
            params = {"model": litellm_model, **extra_params}
            deployments.append({"model_name": tier_name, "litellm_params": params})
            self.active_tiers.setdefault(tier_name, []).append(litellm_model)

        # ------------------------------------------------------------------
        # 1. Cloud Providers (enabled in "cloud" and "hybrid" modes)
        # ------------------------------------------------------------------
        cloud_enabled = mode in ("cloud", "hybrid")

        if cloud_enabled and self.config.groq_api_key and providers_cfg.get("groq", {}).get("enabled", True):
            groq_cfg = providers_cfg.get("groq", {})
            fast_m = groq_cfg.get("fast_model", "groq/openai/gpt-oss-20b")
            smart_m = groq_cfg.get("smart_model", "groq/openai/gpt-oss-120b")
            groq_params = {"api_key": self.config.groq_api_key}

            add_deployment("fast-tier", fast_m, groq_params)
            add_deployment("smart-tier", smart_m, groq_params)
            add_deployment("groq-tier", fast_m, groq_params)
            add_deployment("groq-smart", smart_m, groq_params)

        if cloud_enabled and self.config.openai_api_key and providers_cfg.get("openai", {}).get("enabled", True):
            oai_cfg = providers_cfg.get("openai", {})
            fast_m = oai_cfg.get("fast_model", "openai/gpt-6-luna")
            smart_m = oai_cfg.get("smart_model", "openai/gpt-4o-mini")
            oai_params = {"api_key": self.config.openai_api_key}

            add_deployment("fast-tier", fast_m, oai_params)
            add_deployment("smart-tier", smart_m, oai_params)
            add_deployment("openai-tier", fast_m, oai_params)
            add_deployment("openai-smart", smart_m, oai_params)

        if cloud_enabled and self.config.gemini_api_key and providers_cfg.get("gemini", {}).get("enabled", True):
            gem_cfg = providers_cfg.get("gemini", {})
            fast_m = gem_cfg.get("fast_model", "gemini/gemini-2.5-flash")
            smart_m = gem_cfg.get("smart_model", "gemini/gemini-2.5-pro")
            gem_params = {"api_key": self.config.gemini_api_key}

            add_deployment("fast-tier", fast_m, gem_params)
            add_deployment("smart-tier", smart_m, gem_params)
            add_deployment("gemini-tier", fast_m, gem_params)

        # ------------------------------------------------------------------
        # 2. Local Ollama Provider (enabled in "local" and "hybrid" modes)
        # ------------------------------------------------------------------
        ollama_cfg = providers_cfg.get("ollama", {})
        if mode in ("local", "hybrid") and ollama_cfg.get("enabled", True) and self.config.ollama_api_base:
            local_m = ollama_cfg.get("local_model", "ollama_chat/qwen2.5:3b")
            ollama_params = {"api_base": self.config.ollama_api_base}

            add_deployment("local-tier", local_m, ollama_params)

            # In pure "local" mode (or if no cloud keys exist), map fast/smart to Ollama
            if mode == "local" or "fast-tier" not in self.active_tiers:
                add_deployment("fast-tier", local_m, ollama_params)
            if mode == "local" or "smart-tier" not in self.active_tiers:
                add_deployment("smart-tier", local_m, ollama_params)

        # ------------------------------------------------------------------
        # 3. Filter fallback chains to only reference active tiers
        # ------------------------------------------------------------------
        active_tier_names = set(self.active_tiers.keys())
        valid_fallbacks: list[dict[str, list[str]]] = []
        for rule in self.config.fallbacks:
            for src, targets in rule.items():
                if src in active_tier_names:
                    filtered_targets = [t for t in targets if t in active_tier_names and t != src]
                    if filtered_targets:
                        valid_fallbacks.append({src: filtered_targets})

        self.model_list = deployments
        logger.debug(
            "Built LiteLLM Router | mode=%s | tiers=%s | fallbacks=%s",
            mode,
            self.active_tiers,
            valid_fallbacks,
        )

        return Router(
            model_list=deployments,
            routing_strategy=self.config.routing_strategy,
            fallbacks=valid_fallbacks,
            num_retries=self.config.num_retries,
            timeout=self.config.request_timeout_seconds,
            set_verbose=False,
        )

    def available_models(self) -> list[dict[str, Any]]:
        """Return OpenAI `/v1/models` compatible list of gateway tiers and aliases."""
        now_ts = int(time.time())
        models = [
            {
                "id": "auto",
                "object": "model",
                "created": now_ts,
                "owned_by": "llm-gateway-smart-router",
                "backends": ["fast-tier", "smart-tier"],
            }
        ]
        for tier, backends in self.active_tiers.items():
            models.append(
                {
                    "id": tier,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": "llm-gateway",
                    "backends": backends,
                }
            )
        return models

    def _infer_provider(self, model_name: str, hidden_params: dict[str, Any] | None = None) -> str:
        """Determine human-readable provider name for logging and analytics."""
        if hidden_params and hidden_params.get("custom_llm_provider"):
            raw_prov = str(hidden_params["custom_llm_provider"]).lower()
            return "ollama" if raw_prov == "ollama_chat" else raw_prov
        lower = model_name.lower()
        if "gpt-oss" in lower:
            return "groq"
        for prefix in ("ollama_chat", "ollama", "groq", "openai", "gemini", "anthropic"):
            if lower.startswith(f"{prefix}/"):
                return "ollama" if prefix == "ollama_chat" else prefix
        if ":" in lower or lower.startswith("qwen"):
            return "ollama"
        if lower.startswith("gpt-"):
            return "openai"
        if "llama" in lower or "mixtral" in lower:
            return "groq"
        return "unknown"

    def _calculate_cost(
        self,
        response: Any,
        actual_model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        """
        Compute USD cost using LiteLLM's built-in pricing registry first,
        then fall back to `config.yaml`'s `fallback_pricing_per_1m` table.
        """
        if provider in ("ollama", "ollama_chat"):
            return 0.0

        # 1. Try LiteLLM's built-in pricing calculator
        try:
            cost = float(litellm.completion_cost(completion_response=response))
            if cost > 0:
                return round(cost, 8)
        except Exception as exc:
            logger.debug("LiteLLM built-in cost lookup skipped for %s (%s)", actual_model, exc)

        # 2. Fallback to config.yaml per-1M pricing table
        pricing_map = self.config.fallback_pricing_per_1m
        clean_name = actual_model.split("/", 1)[-1] if "/" in actual_model else actual_model
        rates = pricing_map.get(actual_model) or pricing_map.get(clean_name)

        if not rates:
            for key, candidate_rates in pricing_map.items():
                if key in actual_model:
                    rates = candidate_rates
                    break

        if not rates:
            return 0.0

        input_cost = (prompt_tokens / 1_000_000.0) * float(rates.get("input", 0.0))
        output_cost = (completion_tokens / 1_000_000.0) * float(rates.get("output", 0.0))
        return round(input_cost + output_cost, 8)

    def _pick_fallback_tier(self, failed_tier: str) -> str | None:
        """Find the next available fallback tier from `config.yaml` rules."""
        for rule in self.config.fallbacks:
            if failed_tier in rule:
                for candidate in rule[failed_tier]:
                    if candidate in self.active_tiers and candidate != failed_tier:
                        return candidate
        # Ultimate fallback: any other active tier
        for tier in ("local-tier", "fast-tier", "smart-tier"):
            if tier in self.active_tiers and tier != failed_tier:
                return tier
        return None

    async def _invoke_llm(
        self,
        resolved_tier: str,
        messages: list[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        stream: bool,
        simulate_failure: bool,
    ) -> tuple[Any, bool, str]:
        """
        Call LiteLLM Router (for configured tiers) or `litellm.acompletion`
        (if caller requested a raw provider/model string directly).

        Returns: `(raw_response, fallback_used, final_tier_or_model)`
        """
        call_kwargs: dict[str, Any] = {
            "messages": messages,
            "stream": stream,
        }
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        if tools:
            call_kwargs["tools"] = tools
            if tool_choice is not None:
                call_kwargs["tool_choice"] = tool_choice

        fallback_used = False
        target = resolved_tier

        # Demo/Test Chaos Mode: intentionally simulate a primary provider outage
        # (e.g., HTTP 429 RateLimitError) so we can verify & demonstrate automatic failover.
        if simulate_failure:
            fallback_target = self._pick_fallback_tier(resolved_tier)
            logger.warning(
                "Simulated primary failure on tier='%s' -> triggering automatic fallback to '%s'",
                resolved_tier,
                fallback_target or resolved_tier,
            )
            fallback_used = True
            target = fallback_target or resolved_tier

        try:
            if target in self.active_tiers:
                logger.debug(
                    "Invoking LiteLLM Router | tier=%s | backends=%s | stream=%s",
                    target,
                    self.active_tiers[target],
                    stream,
                )
                resp = await self.router.acompletion(model=target, **call_kwargs)
            else:
                logger.debug(
                    "Invoking direct LiteLLM completion | model=%s | stream=%s",
                    target,
                    stream,
                )
                resp = await litellm.acompletion(model=target, **call_kwargs)
            return resp, fallback_used, target

        except Exception as primary_exc:
            # Explicit cross-tier fallback safety net if LiteLLM's internal retries also fail
            fallback_target = self._pick_fallback_tier(target)
            if not fallback_target:
                logger.error("Primary tier '%s' failed and no fallback tier available: %s", target, primary_exc)
                raise

            logger.warning(
                "Primary tier '%s' failed (%s: %s) -> falling back to '%s'",
                target,
                type(primary_exc).__name__,
                primary_exc,
                fallback_target,
            )
            resp = await self.router.acompletion(model=fallback_target, **call_kwargs)
            return resp, True, fallback_target

    def _run_preflight(
        self,
        request_id: str,
        requested_model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        agent_id: str,
        session_id: str,
        budget_override_usd: float | None,
        bypass_guardrails: bool,
        start_time: float,
    ) -> tuple[GuardrailResult, RoutingDecision]:
        """Run Guardrails -> Budget Guard -> Smart Router before any LLM call."""
        # Step 1: Input Guardrails (PII redaction + prompt-injection blocking)
        guard_result = self.guardrails.inspect_and_sanitize(messages, bypass=bypass_guardrails)
        if not guard_result.allowed:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            self.db.log_request(
                RequestLogRecord(
                    request_id=request_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    requested_model=requested_model,
                    resolved_tier="blocked",
                    actual_model="none",
                    provider="gateway",
                    routing_reason="Blocked by input guardrails",
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    cost_usd=0.0,
                    estimated_savings_usd=0.0,
                    latency_ms=latency_ms,
                    cache_hit=False,
                    fallback_used=False,
                    guardrail_action=guard_result.action,
                    pii_redacted_count=0,
                    status="blocked_guardrail",
                    error_message=guard_result.blocked_reason,
                )
            )
            raise GuardrailBlockedError(
                guard_result.blocked_reason or "Blocked by input guardrails",
                rule=guard_result.matched_rule,
            )

        # Step 2: Per-Agent Budget Guard (protects against runaway agent loops)
        if self.config.budgets_enabled:
            limit_usd = (
                budget_override_usd
                if budget_override_usd is not None
                else self.config.default_agent_budget_usd
            )
            budget = self.db.check_budget(agent_id, limit_usd)
            if budget.exceeded:
                latency_ms = (time.perf_counter() - start_time) * 1000.0
                err_msg = (
                    f"Agent '{agent_id}' exceeded budget cap: "
                    f"${budget.spent_usd:.6f} / ${budget.budget_limit_usd:.6f}"
                )
                self.db.log_request(
                    RequestLogRecord(
                        request_id=request_id,
                        agent_id=agent_id,
                        session_id=session_id,
                        requested_model=requested_model,
                        resolved_tier="blocked",
                        actual_model="none",
                        provider="gateway",
                        routing_reason="Blocked by per-agent budget guard",
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        cost_usd=0.0,
                        estimated_savings_usd=0.0,
                        latency_ms=latency_ms,
                        cache_hit=False,
                        fallback_used=False,
                        guardrail_action=guard_result.action,
                        pii_redacted_count=guard_result.pii_redacted_count,
                        status="blocked_budget",
                        error_message=err_msg,
                    )
                )
                raise AgentBudgetExceededError(agent_id, budget.spent_usd, budget.budget_limit_usd)

        # Step 3: Smart Query Router (`auto` -> `fast-tier` or `smart-tier`)
        decision = self.smart_router.resolve(
            requested_model=requested_model,
            messages=guard_result.sanitized_messages,
            tools=tools,
        )
        return guard_result, decision

    async def chat_completions(
        self,
        requested_model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = 0.2,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        agent_id: str = "default-agent",
        session_id: str = "default-session",
        budget_override_usd: float | None = None,
        bypass_cache: bool = False,
        bypass_guardrails: bool = False,
        simulate_failure: bool = False,
    ) -> ExecutionResult:
        """Execute a full non-streaming chat completion through the gateway pipeline."""
        start_time = time.perf_counter()
        request_id = f"gw-{uuid.uuid4().hex[:12]}"
        token = request_id_ctx.set(request_id)

        try:
            logger.debug(
                "Incoming request | agent=%s | session=%s | model=%s | msgs=%d | tools=%d",
                agent_id,
                session_id,
                requested_model,
                len(messages),
                len(tools) if tools else 0,
            )

            guard_result, decision = self._run_preflight(
                request_id=request_id,
                requested_model=requested_model,
                messages=messages,
                tools=tools,
                agent_id=agent_id,
                session_id=session_id,
                budget_override_usd=budget_override_usd,
                bypass_guardrails=bypass_guardrails,
                start_time=start_time,
            )

            # Step 4: Exact-Match Cache Lookup (skipped if simulate_failure or bypass_cache)
            cacheable = self.cache.is_cacheable(
                temperature=temperature,
                stream=False,
                bypass=bypass_cache or simulate_failure,
            )
            cache_key = (
                self.cache.build_key(
                    decision.resolved_tier,
                    guard_result.sanitized_messages,
                    temperature,
                    max_tokens,
                    tools,
                )
                if cacheable
                else ""
            )

            if cacheable:
                cached = self.cache.get(cache_key)
                if cached is not None:
                    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                    usage = cached.response_payload.get("usage") or {}
                    metadata = {
                        "request_id": request_id,
                        "agent_id": agent_id,
                        "session_id": session_id,
                        "requested_model": requested_model,
                        "resolved_tier": decision.resolved_tier,
                        "actual_model": cached.actual_model,
                        "provider": cached.provider,
                        "routing_reason": decision.reason,
                        "cache_hit": True,
                        "fallback_used": False,
                        "pii_redacted_count": guard_result.pii_redacted_count,
                        "pii_types": guard_result.pii_types,
                        "cost_usd": 0.0,
                        "estimated_savings_usd": cached.original_cost_usd,
                        "latency_ms": latency_ms,
                    }
                    payload = cached.response_payload
                    payload["gateway_metadata"] = metadata

                    self.db.log_request(
                        RequestLogRecord(
                            request_id=request_id,
                            agent_id=agent_id,
                            session_id=session_id,
                            requested_model=requested_model,
                            resolved_tier=decision.resolved_tier,
                            actual_model=cached.actual_model,
                            provider=cached.provider,
                            routing_reason=decision.reason,
                            prompt_tokens=int(usage.get("prompt_tokens", 0)),
                            completion_tokens=int(usage.get("completion_tokens", 0)),
                            total_tokens=int(usage.get("total_tokens", 0)),
                            cost_usd=0.0,
                            estimated_savings_usd=cached.original_cost_usd,
                            latency_ms=latency_ms,
                            cache_hit=True,
                            fallback_used=False,
                            guardrail_action=guard_result.action,
                            pii_redacted_count=guard_result.pii_redacted_count,
                            status="success",
                        )
                    )
                    return ExecutionResult(response_payload=payload, metadata=metadata)

            # Step 5: Execute upstream LLM call via LiteLLM Router (with retries & fallbacks)
            raw_resp, fallback_used, final_tier = await self._invoke_llm(
                resolved_tier=decision.resolved_tier,
                messages=guard_result.sanitized_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                stream=False,
                simulate_failure=simulate_failure,
            )

            latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            resp_dict = (
                raw_resp.model_dump()
                if hasattr(raw_resp, "model_dump")
                else dict(raw_resp)
            )
            hidden_params = getattr(raw_resp, "_hidden_params", {}) or {}
            actual_model = str(resp_dict.get("model") or final_tier)
            provider = self._infer_provider(actual_model, hidden_params)

            # Check if LiteLLM Router itself fell back to another tier/provider internally
            if final_tier != decision.resolved_tier:
                fallback_used = True

            usage = resp_dict.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)

            cost_usd = self._calculate_cost(
                response=raw_resp,
                actual_model=actual_model,
                provider=provider,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

            # Step 6: Populate exact-match cache for future identical requests
            if cacheable and cache_key:
                self.cache.set(
                    key=cache_key,
                    response_payload=resp_dict,
                    original_cost_usd=cost_usd,
                    actual_model=actual_model,
                    provider=provider,
                )

            metadata = {
                "request_id": request_id,
                "agent_id": agent_id,
                "session_id": session_id,
                "requested_model": requested_model,
                "resolved_tier": decision.resolved_tier,
                "actual_model": actual_model,
                "provider": provider,
                "routing_reason": decision.reason,
                "cache_hit": False,
                "fallback_used": fallback_used,
                "pii_redacted_count": guard_result.pii_redacted_count,
                "pii_types": guard_result.pii_types,
                "cost_usd": cost_usd,
                "estimated_savings_usd": 0.0,
                "latency_ms": latency_ms,
            }
            resp_dict["gateway_metadata"] = metadata

            self.db.log_request(
                RequestLogRecord(
                    request_id=request_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    requested_model=requested_model,
                    resolved_tier=decision.resolved_tier,
                    actual_model=actual_model,
                    provider=provider,
                    routing_reason=decision.reason,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    cost_usd=cost_usd,
                    estimated_savings_usd=0.0,
                    latency_ms=latency_ms,
                    cache_hit=False,
                    fallback_used=fallback_used,
                    guardrail_action=guard_result.action,
                    pii_redacted_count=guard_result.pii_redacted_count,
                    status="success",
                )
            )

            logger.debug(
                "Completed request | model=%s | provider=%s | tokens=%d | cost=$%.6f | fallback=%s | latency=%.1fms",
                actual_model,
                provider,
                total_tokens,
                cost_usd,
                fallback_used,
                latency_ms,
            )
            return ExecutionResult(response_payload=resp_dict, metadata=metadata)

        except (GuardrailBlockedError, AgentBudgetExceededError):
            raise
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            logger.exception("Gateway execution error: %s", exc)
            self.db.log_request(
                RequestLogRecord(
                    request_id=request_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    requested_model=requested_model,
                    resolved_tier=requested_model,
                    actual_model="error",
                    provider="error",
                    routing_reason="Upstream execution error",
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    cost_usd=0.0,
                    estimated_savings_usd=0.0,
                    latency_ms=latency_ms,
                    cache_hit=False,
                    fallback_used=False,
                    guardrail_action="passed",
                    pii_redacted_count=0,
                    status="error",
                    error_message=str(exc),
                )
            )
            raise
        finally:
            request_id_ctx.reset(token)

    async def stream_chat_completions(
        self,
        requested_model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = 0.2,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        agent_id: str = "default-agent",
        session_id: str = "default-session",
        budget_override_usd: float | None = None,
        bypass_guardrails: bool = False,
        simulate_failure: bool = False,
    ) -> tuple[AsyncGenerator[str, None], dict[str, Any]]:
        """
        Execute an SSE streaming (`stream=True`) chat completion.

        Preflight checks (Guardrails, Budget Guard, Smart Router) run BEFORE
        the HTTP 200 stream opens so blocked requests still return proper HTTP
        400/429 errors instead of broken streams.
        """
        start_time = time.perf_counter()
        request_id = f"gw-{uuid.uuid4().hex[:12]}"
        token = request_id_ctx.set(request_id)

        try:
            guard_result, decision = self._run_preflight(
                request_id=request_id,
                requested_model=requested_model,
                messages=messages,
                tools=tools,
                agent_id=agent_id,
                session_id=session_id,
                budget_override_usd=budget_override_usd,
                bypass_guardrails=bypass_guardrails,
                start_time=start_time,
            )

            raw_stream, fallback_used, final_tier = await self._invoke_llm(
                resolved_tier=decision.resolved_tier,
                messages=guard_result.sanitized_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                tool_choice=tool_choice,
                stream=True,
                simulate_failure=simulate_failure,
            )
        finally:
            request_id_ctx.reset(token)

        header_meta = {
            "request_id": request_id,
            "resolved_tier": decision.resolved_tier,
            "routing_reason": decision.reason,
            "fallback_used": fallback_used or (final_tier != decision.resolved_tier),
            "pii_redacted_count": guard_result.pii_redacted_count,
        }

        async def event_generator() -> AsyncGenerator[str, None]:
            stream_token = request_id_ctx.set(request_id)
            actual_model = final_tier
            chunk_count = 0
            try:
                async for chunk in raw_stream:
                    chunk_dict = (
                        chunk.model_dump()
                        if hasattr(chunk, "model_dump")
                        else dict(chunk)
                    )
                    if chunk_dict.get("model"):
                        actual_model = str(chunk_dict["model"])
                    chunk_count += 1
                    yield f"data: {json.dumps(chunk_dict)}\n\n"
                yield "data: [DONE]\n\n"

                latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                provider = self._infer_provider(actual_model)
                self.db.log_request(
                    RequestLogRecord(
                        request_id=request_id,
                        agent_id=agent_id,
                        session_id=session_id,
                        requested_model=requested_model,
                        resolved_tier=decision.resolved_tier,
                        actual_model=actual_model,
                        provider=provider,
                        routing_reason=decision.reason,
                        prompt_tokens=0,
                        completion_tokens=chunk_count,
                        total_tokens=chunk_count,
                        cost_usd=0.0,
                        estimated_savings_usd=0.0,
                        latency_ms=latency_ms,
                        cache_hit=False,
                        fallback_used=header_meta["fallback_used"],
                        guardrail_action=guard_result.action,
                        pii_redacted_count=guard_result.pii_redacted_count,
                        status="success",
                    )
                )
                logger.debug(
                    "Completed SSE stream | model=%s | chunks=%d | latency=%.1fms",
                    actual_model,
                    chunk_count,
                    latency_ms,
                )
            finally:
                request_id_ctx.reset(stream_token)

        return event_generator(), header_meta

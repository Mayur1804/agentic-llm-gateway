"""
Configuration Loader (`.env` + `config.yaml`).

Centralizes all runtime configuration so every feature module reads strongly
typed settings instead of scattering `os.getenv()` calls across the codebase.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from app.logging_config import get_logger

logger = get_logger("config")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class GatewayConfig:
    """Typed container for all gateway settings loaded from YAML and `.env`."""

    # Runtime & server
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "DEBUG"
    gateway_api_key: str = "gw-dev-local-key"
    gateway_mode: str = "hybrid"  # "local" | "cloud" | "hybrid"
    database_path: str = "./gateway_logs.db"
    default_tier: str = "auto"
    request_timeout_seconds: int = 90
    num_retries: int = 1

    # Provider secrets & endpoints (never logged in plaintext!)
    groq_api_key: str = ""
    openai_api_key: str = ""
    gemini_api_key: str = ""
    ollama_api_base: str = "http://localhost:11434"

    # Routing & fallbacks
    routing_strategy: str = "simple-shuffle"
    fallbacks: list[dict[str, list[str]]] = field(default_factory=list)

    # Smart Router
    complexity_threshold: int = 3
    long_prompt_chars: int = 400
    complex_keywords: list[str] = field(default_factory=list)

    # Caching
    cache_enabled: bool = True
    cache_ttl_seconds: int = 300
    cache_max_entries: int = 500
    cache_max_temperature: float = 0.7

    # Guardrails
    guardrails_enabled: bool = True
    redact_pii: bool = True
    block_prompt_injection: bool = True

    # Agent budgets
    budgets_enabled: bool = True
    default_agent_budget_usd: float = 0.10

    # Raw provider & pricing configs from config.yaml
    providers: dict[str, dict[str, Any]] = field(default_factory=dict)
    fallback_pricing_per_1m: dict[str, dict[str, float]] = field(default_factory=dict)

    def active_cloud_providers(self) -> list[str]:
        """Return list of cloud providers that have an API key configured."""
        active: list[str] = []
        if self.groq_api_key.strip():
            active.append("groq")
        if self.openai_api_key.strip():
            active.append("openai")
        if self.gemini_api_key.strip():
            active.append("gemini")
        return active


def load_config(config_path: str | Path | None = None, env_path: str | Path | None = None) -> GatewayConfig:
    """
    Load `.env` first, then merge `config.yaml` with environment overrides.

    Environment variables take precedence for secrets, `GATEWAY_MODE`,
    `LOG_LEVEL`, `DATABASE_PATH`, and `DEFAULT_AGENT_BUDGET_USD`.
    """
    resolved_env = Path(env_path) if env_path else PROJECT_ROOT / ".env"
    if resolved_env.exists():
        # override=False preserves test/shell-injected env vars (e.g., GATEWAY_MODE=local)
        load_dotenv(resolved_env, override=False)

    resolved_yaml = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    raw: dict[str, Any] = {}
    if resolved_yaml.exists():
        with resolved_yaml.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

    gw = raw.get("gateway", {})
    rt = raw.get("routing", {})
    sr = raw.get("smart_router", {})
    ca = raw.get("cache", {})
    gr = raw.get("guardrails", {})
    bg = raw.get("budgets", {})

    cfg = GatewayConfig(
        host=os.getenv("GATEWAY_HOST", gw.get("host", "0.0.0.0")),
        port=int(os.getenv("GATEWAY_PORT", gw.get("port", 8000))),
        log_level=os.getenv("LOG_LEVEL", gw.get("log_level", "DEBUG")).upper(),
        gateway_api_key=os.getenv("GATEWAY_API_KEY", "gw-dev-local-key"),
        gateway_mode=os.getenv("GATEWAY_MODE", "hybrid").lower(),
        database_path=os.getenv("DATABASE_PATH", "./gateway_logs.db"),
        default_tier=gw.get("default_tier", "auto"),
        request_timeout_seconds=int(gw.get("request_timeout_seconds", 90)),
        num_retries=int(gw.get("num_retries", 1)),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        ollama_api_base=os.getenv("OLLAMA_API_BASE", "http://localhost:11434").strip(),
        routing_strategy=rt.get("strategy", "simple-shuffle"),
        fallbacks=rt.get("fallbacks", []),
        complexity_threshold=int(sr.get("complexity_threshold", 3)),
        long_prompt_chars=int(sr.get("long_prompt_chars", 400)),
        complex_keywords=sr.get("complex_keywords", []),
        cache_enabled=bool(ca.get("enabled", True)),
        cache_ttl_seconds=int(ca.get("ttl_seconds", 300)),
        cache_max_entries=int(ca.get("max_entries", 500)),
        cache_max_temperature=float(ca.get("max_temperature_to_cache", 0.7)),
        guardrails_enabled=bool(gr.get("enabled", True)),
        redact_pii=bool(gr.get("redact_pii", True)),
        block_prompt_injection=bool(gr.get("block_prompt_injection", True)),
        budgets_enabled=bool(bg.get("enabled", True)),
        default_agent_budget_usd=float(
            os.getenv("DEFAULT_AGENT_BUDGET_USD", bg.get("default_agent_budget_usd", 0.10))
        ),
        providers=raw.get("providers", {}),
        fallback_pricing_per_1m=raw.get("fallback_pricing_per_1m", {}),
    )

    logger.debug(
        "Loaded GatewayConfig | mode=%s | cloud_providers=%s | ollama_base=%s | budget_cap=$%.4f",
        cfg.gateway_mode,
        cfg.active_cloud_providers(),
        cfg.ollama_api_base,
        cfg.default_agent_budget_usd,
    )
    return cfg

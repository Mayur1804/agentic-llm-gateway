"""
OpenAI-Compatible Pydantic Schemas.

Defines request and response models that match the OpenAI `/v1/chat/completions`
contract so standard clients (`openai` SDK, LangChain, LangGraph, curl) can talk
to this gateway simply by changing `base_url`.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """Single message in an OpenAI chat conversation (supports text & tool calls)."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: Any = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    """
    OpenAI-compatible `/v1/chat/completions` request body.

    Extra fields (e.g., `response_format`, `top_p`, `seed`) are preserved via
    `extra="allow"` and forwarded cleanly to LiteLLM.
    """

    model_config = ConfigDict(extra="allow")

    model: str = Field(
        default="auto",
        description=(
            "Target model or gateway tier: 'auto' (Smart Router), 'fast-tier', "
            "'smart-tier', 'local-tier', 'groq-tier', 'openai-tier', or an exact LiteLLM model ID."
        ),
    )
    messages: list[ChatMessage]
    temperature: float | None = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    user: str | None = None


class GatewayTraceMetadata(BaseModel):
    """Extra observability metadata returned alongside OpenAI response fields."""

    request_id: str
    agent_id: str
    session_id: str
    requested_model: str
    resolved_tier: str
    actual_model: str
    provider: str
    routing_reason: str
    cache_hit: bool
    fallback_used: bool
    pii_redacted_count: int
    pii_types: list[str] = Field(default_factory=list)
    cost_usd: float
    estimated_savings_usd: float
    latency_ms: float

"""
Smart Query Router Module.

When a client sends `model="auto"`, this module analyzes the incoming prompt
complexity and decides whether to route it to:
  - `fast-tier`  (cheaper, lower-latency models for simple Q&A / classification)
  - `smart-tier` (stronger models for multi-step reasoning, coding, tool-use, architecture)

In pure local testing mode (`GATEWAY_MODE=local`), both tiers map cleanly to
local Ollama while still recording the exact Smart Router decision for debugging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.logging_config import get_logger

logger = get_logger("smart_router")


@dataclass
class RoutingDecision:
    """Structured result emitted by the Smart Router for observability & headers."""

    requested_model: str
    resolved_tier: str
    complexity_score: int
    reason: str


class SmartRouter:
    """
    Heuristic complexity scorer for zero-latency (<1ms) prompt routing.

    Signals scored:
      +2 : Prompt contains code fences (```) or explicit coding/debugging cues
      +2 : Tool definitions (`tools`) attached (agentic function-calling step)
      +1 : Each matched complex keyword (capped at +3)
      +1 : Long user prompt (> `long_prompt_chars`)
      +1 : Deep multi-turn conversation (>= 6 messages)
    """

    def __init__(
        self,
        complexity_threshold: int = 3,
        long_prompt_chars: int = 400,
        complex_keywords: list[str] | None = None,
    ) -> None:
        self.complexity_threshold = complexity_threshold
        self.long_prompt_chars = long_prompt_chars
        self.complex_keywords = [kw.lower() for kw in (complex_keywords or [])]

    def resolve(
        self,
        requested_model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> RoutingDecision:
        """
        Decide which gateway tier or explicit model should handle this request.

        If the caller explicitly specified a tier or model (anything other than
        `"auto"`), we respect their choice directly without overriding it.
        """
        normalized = (requested_model or "auto").strip()
        if normalized.lower() != "auto":
            decision = RoutingDecision(
                requested_model=normalized,
                resolved_tier=normalized,
                complexity_score=0,
                reason=f"Explicit model/tier requested: {normalized}",
            )
            logger.debug(
                "SmartRouter PASSTHROUGH | requested=%s -> resolved=%s",
                requested_model,
                decision.resolved_tier,
            )
            return decision

        # Extract the latest user prompt (plus overall text length) for scoring
        user_texts = [
            m.get("content", "")
            for m in messages
            if m.get("role") == "user" and isinstance(m.get("content"), str)
        ]
        latest_prompt = user_texts[-1] if user_texts else ""
        lower_prompt = latest_prompt.lower()

        score = 0
        reasons: list[str] = []

        # Signal 1: Code blocks
        if "```" in latest_prompt or "def " in latest_prompt or "class " in latest_prompt:
            score += 2
            reasons.append("code_block(+2)")

        # Signal 2: Agentic tool-calling definitions attached
        if tools:
            score += 2
            reasons.append(f"tools_attached={len(tools)}(+2)")

        # Signal 3: Complex domain/reasoning keywords (capped at +3)
        matched_keywords = [kw for kw in self.complex_keywords if kw in lower_prompt]
        if matched_keywords:
            kw_points = min(3, len(matched_keywords))
            score += kw_points
            reasons.append(f"keywords={matched_keywords[:3]}(+{kw_points})")

        # Signal 4: Prompt length
        if len(latest_prompt) >= self.long_prompt_chars:
            score += 1
            reasons.append(f"long_prompt={len(latest_prompt)}chars(+1)")

        # Signal 5: Multi-turn conversation depth
        if len(messages) >= 6:
            score += 1
            reasons.append(f"multi_turn={len(messages)}msgs(+1)")

        selected_tier = "smart-tier" if score >= self.complexity_threshold else "fast-tier"
        reason_str = (
            f"score={score} (threshold={self.complexity_threshold}) -> {selected_tier}"
            + (f" [{', '.join(reasons)}]" if reasons else " [simple_query]")
        )

        decision = RoutingDecision(
            requested_model=normalized,
            resolved_tier=selected_tier,
            complexity_score=score,
            reason=reason_str,
        )
        logger.debug("SmartRouter DECISION | %s", decision.reason)
        return decision

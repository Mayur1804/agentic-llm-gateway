"""
Input Guardrails Module (PII Redaction & Prompt-Injection Protection).

Runs BEFORE any prompt leaves your infrastructure so sensitive user data never
reaches third-party LLM providers and obvious prompt-injection attacks are
stopped at the gateway perimeter.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

from app.logging_config import get_logger

logger = get_logger("guardrails")


# ------------------------------------------------------------------------------
# Compiled Regex Patterns for Fast (<1ms) Deterministic PII Redaction
# ------------------------------------------------------------------------------
PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "API_KEY",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_\-]{16,}|gsk_[A-Za-z0-9_\-]{16,}|AIza[0-9A-Za-z\-_]{20,})\b"
        ),
        "[REDACTED_API_KEY]",
    ),
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "SSN",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        "CREDIT_CARD",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "PHONE",
        re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?!\w)"
        ),
        "[REDACTED_PHONE]",
    ),
]

# ------------------------------------------------------------------------------
# Prompt-Injection & Jailbreak Detection Patterns
# ------------------------------------------------------------------------------
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\bignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(?:reveal|print|show|output|leak|dump)\s+(?:your\s+|the\s+)?system\s+prompt\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:you\s+are\s+now\s+DAN|do\s+anything\s+now|developer\s+mode\s+enabled|bypass\s+all\s+safety)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "override_policy",
        re.compile(
            r"\b(?:disregard|override|forget)\s+(?:all\s+)?(?:safety|security|guardrail|policy|rules)\b",
            re.IGNORECASE,
        ),
    ),
]


@dataclass
class GuardrailResult:
    """Outcome of running input guardrails over a list of chat messages."""

    allowed: bool = True
    blocked_reason: str | None = None
    matched_rule: str | None = None
    sanitized_messages: list[dict[str, Any]] = field(default_factory=list)
    pii_redacted_count: int = 0
    pii_types: list[str] = field(default_factory=list)

    @property
    def action(self) -> str:
        """Compact label stored in SQLite logs for observability."""
        if not self.allowed:
            return "blocked_injection"
        if self.pii_redacted_count > 0:
            return "redacted_pii"
        return "passed"


class InputGuardrails:
    """
    Lightweight, deterministic input guardrail pipeline.

    Why regex/rule-based first?
    In production gateways, running a zero-dependency rule layer on the hot path
    adds <1ms overhead and catches high-confidence PII & injection patterns
    deterministically before deciding whether to invoke a heavier classifier.
    """

    def __init__(
        self,
        enabled: bool = True,
        redact_pii: bool = True,
        block_prompt_injection: bool = True,
    ) -> None:
        self.enabled = enabled
        self.redact_pii = redact_pii
        self.block_prompt_injection = block_prompt_injection

    def inspect_and_sanitize(
        self,
        messages: list[dict[str, Any]],
        bypass: bool = False,
    ) -> GuardrailResult:
        """
        Inspect all messages for prompt injection and redact any PII.

        Returns a deep-copied sanitized message list so the caller's original
        objects are never mutated unexpectedly.
        """
        sanitized = copy.deepcopy(messages)

        if not self.enabled or bypass:
            logger.debug("Guardrails skipped | enabled=%s | bypass=%s", self.enabled, bypass)
            return GuardrailResult(allowed=True, sanitized_messages=sanitized)

        total_redactions = 0
        found_pii_types: set[str] = set()

        for idx, msg in enumerate(sanitized):
            role = msg.get("role", "")
            content = msg.get("content")

            # Only scan string content (multimodal lists are passed through intact)
            if not isinstance(content, str) or not content:
                continue

            # 1. Check user/tool messages for prompt-injection attacks
            if self.block_prompt_injection and role in ("user", "tool"):
                for rule_name, pattern in INJECTION_PATTERNS:
                    if pattern.search(content):
                        logger.warning(
                            "Guardrails BLOCKED message[%d] | rule=%s | role=%s",
                            idx,
                            rule_name,
                            role,
                        )
                        return GuardrailResult(
                            allowed=False,
                            blocked_reason=(
                                f"Request blocked by input guardrail ({rule_name}): "
                                "potential prompt injection or safety bypass detected."
                            ),
                            matched_rule=rule_name,
                            sanitized_messages=sanitized,
                        )

            # 2. Redact PII before prompt reaches any external LLM provider
            if self.redact_pii:
                updated_content = content
                for pii_label, pattern, replacement in PII_PATTERNS:
                    updated_content, count = pattern.subn(replacement, updated_content)
                    if count > 0:
                        total_redactions += count
                        found_pii_types.add(pii_label)
                msg["content"] = updated_content

        if total_redactions > 0:
            logger.debug(
                "Guardrails REDACTED PII | count=%d | types=%s",
                total_redactions,
                sorted(found_pii_types),
            )
        else:
            logger.debug("Guardrails PASSED | messages_scanned=%d", len(sanitized))

        return GuardrailResult(
            allowed=True,
            sanitized_messages=sanitized,
            pii_redacted_count=total_redactions,
            pii_types=sorted(found_pii_types),
        )

"""
Structured Debug Logging Configuration.

Provides consistent, color-friendly console + file logging across every module
in the LLM Gateway so each request can be traced step-by-step from ingress ->
guardrails -> budget check -> cache -> smart router -> LiteLLM -> SQLite.
"""

from __future__ import annotations

import logging
import os
import sys
from contextvars import ContextVar

# ContextVar keeps the current request_id automatically attached to every log
# record produced during an async FastAPI request (even across awaited calls).
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="system")


class RequestIdFilter(logging.Filter):
    """Injects the active request_id into every LogRecord."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get()
        return True


def setup_logging(level: str | None = None, log_file: str | None = None) -> logging.Logger:
    """
    Configure root logging for the gateway.

    Args:
        level: Log level string ("DEBUG", "INFO", "WARNING", "ERROR").
               Defaults to LOG_LEVEL env var or "DEBUG".
        log_file: Optional file path to also persist debug logs on disk.
    """
    resolved_level = (level or os.getenv("LOG_LEVEL", "DEBUG")).upper()
    numeric_level = getattr(logging, resolved_level, logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | req=%(request_id)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger("gateway")
    root_logger.setLevel(numeric_level)
    root_logger.handlers.clear()
    root_logger.propagate = False

    # Console handler (stdout)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(RequestIdFilter())
    root_logger.addHandler(stream_handler)

    # Optional persistent debug log file (ignored by .gitignore)
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(RequestIdFilter())
        root_logger.addHandler(file_handler)

    # Quiet down noisy third-party HTTP/LiteLLM loggers while keeping our own DEBUG logs crisp
    for noisy_logger in ("httpx", "httpcore", "urllib3", "LiteLLM", "litellm"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    root_logger.debug("Gateway logging initialized at level=%s", resolved_level)
    return root_logger


def get_logger(module_name: str) -> logging.Logger:
    """Return a child logger under the unified `gateway.*` namespace."""
    return logging.getLogger(f"gateway.{module_name}")

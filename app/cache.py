"""
Exact-Match TTL Response Cache Module.

Caches deterministic LLM responses in memory keyed by a canonical SHA-256 hash
of `(resolved_tier, messages, temperature, max_tokens, tools)`.

Benefits:
  - Instant (<2ms) response on repeated prompts
  - $0 upstream API cost on cache hits
  - Accurate tracking of `estimated_savings_usd` (using the original call's cost)
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from dataclasses import dataclass
from typing import Any

from app.logging_config import get_logger

logger = get_logger("cache")


@dataclass
class CacheEntry:
    """Stored response payload plus metadata for TTL expiry and cost-savings tracking."""

    response_payload: dict[str, Any]
    original_cost_usd: float
    actual_model: str
    provider: str
    expires_at: float
    hit_count: int = 0


class ResponseCache:
    """Thread-safe in-memory TTL cache with LRU-style eviction on max_entries."""

    def __init__(
        self,
        enabled: bool = True,
        ttl_seconds: int = 300,
        max_entries: int = 500,
        max_temperature: float = 0.7,
    ) -> None:
        self.enabled = enabled
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.max_temperature = max_temperature
        self._store: dict[str, CacheEntry] = {}
        self._lock = threading.Lock()

    def build_key(
        self,
        resolved_tier: str,
        messages: list[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        tools: list[dict[str, Any]] | None,
    ) -> str:
        """Create a deterministic SHA-256 cache key from request parameters."""
        canonical = {
            "tier": resolved_tier,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "tools": tools,
        }
        serialized = json.dumps(canonical, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def is_cacheable(self, temperature: float | None, stream: bool, bypass: bool) -> bool:
        """Check whether a request is eligible for exact-match caching."""
        if not self.enabled or bypass or stream:
            return False
        if temperature is not None and temperature > self.max_temperature:
            return False
        return True

    def get(self, key: str) -> CacheEntry | None:
        """Return a deep copy of a valid (non-expired) cached entry, or None."""
        now = time.time()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                logger.debug("Cache MISS | key=%s", key[:12])
                return None

            if now >= entry.expires_at:
                del self._store[key]
                logger.debug("Cache EXPIRED | key=%s", key[:12])
                return None

            entry.hit_count += 1
            logger.debug(
                "Cache HIT | key=%s | hit_count=%d | saved=$%.6f",
                key[:12],
                entry.hit_count,
                entry.original_cost_usd,
            )
            return copy.deepcopy(entry)

    def set(
        self,
        key: str,
        response_payload: dict[str, Any],
        original_cost_usd: float,
        actual_model: str,
        provider: str,
    ) -> None:
        """Store a response payload with TTL and bounded memory size."""
        now = time.time()
        with self._lock:
            # Evict expired items first, then oldest entry if still at capacity
            if len(self._store) >= self.max_entries:
                expired_keys = [k for k, v in self._store.items() if now >= v.expires_at]
                for k in expired_keys:
                    del self._store[k]
                if len(self._store) >= self.max_entries and self._store:
                    oldest_key = next(iter(self._store))
                    del self._store[oldest_key]

            self._store[key] = CacheEntry(
                response_payload=copy.deepcopy(response_payload),
                original_cost_usd=original_cost_usd,
                actual_model=actual_model,
                provider=provider,
                expires_at=now + self.ttl_seconds,
            )
            logger.debug(
                "Cache SET | key=%s | ttl=%ds | entries=%d",
                key[:12],
                self.ttl_seconds,
                len(self._store),
            )

    def clear(self) -> int:
        """Flush all cached entries (useful for testing & live demos)."""
        with self._lock:
            count = len(self._store)
            self._store.clear()
        logger.debug("Cache CLEARED | evicted=%d", count)
        return count

    def size(self) -> int:
        """Return number of currently stored cache entries."""
        with self._lock:
            return len(self._store)

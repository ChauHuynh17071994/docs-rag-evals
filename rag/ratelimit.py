"""Token-bucket rate limiting per client.

Each client (API key id, or the client address when auth is off) gets a bucket holding
``per_minute`` tokens that refills continuously. A request takes one token; an empty
bucket means HTTP 429 with a ``Retry-After`` header saying when the next token arrives.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable
from functools import lru_cache

from fastapi import HTTPException, Request


class TokenBucketLimiter:
    def __init__(
        self,
        per_minute: float,
        burst: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        max_clients: int = 10_000,
    ) -> None:
        if per_minute <= 0:
            raise ValueError("per_minute must be positive")
        self.rate = per_minute / 60.0  # tokens per second
        self.capacity = float(burst if burst is not None else per_minute)
        self.clock = clock
        self.max_clients = max_clients
        self._buckets: dict[str, tuple[float, float]] = {}  # client -> (tokens, last update)
        self._lock = threading.Lock()
        self.rejected = 0

    def acquire(self, client: str) -> float:
        """Take a token for ``client``. Returns 0 if allowed, else seconds until a token is free."""
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(client, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._buckets[client] = (tokens - 1, now)
                self._evict()
                return 0.0
            self._buckets[client] = (tokens, now)
            self.rejected += 1
            return (1 - tokens) / self.rate

    def _evict(self) -> None:
        # Drop the oldest buckets; a dropped client simply starts again with a full bucket.
        while len(self._buckets) > self.max_clients:
            self._buckets.pop(next(iter(self._buckets)))


@lru_cache(maxsize=1)
def get_limiter() -> TokenBucketLimiter | None:
    """Limiter from ``RAG_RATE_LIMIT`` (requests per minute per client; 0 or unset: off)."""
    per_minute = float(os.environ.get("RAG_RATE_LIMIT", "0"))
    if per_minute <= 0:
        return None
    burst = os.environ.get("RAG_RATE_BURST")
    return TokenBucketLimiter(per_minute, burst=float(burst) if burst else None)


def client_id(request: Request) -> str:
    key = getattr(request.state, "key_id", None)
    if key:
        return f"key:{key}"
    return f"ip:{request.client.host if request.client else 'unknown'}"


def rate_limit(request: Request) -> None:
    """FastAPI dependency: 429 with ``Retry-After`` when the client's bucket is empty."""
    limiter = get_limiter()
    if limiter is None:
        return
    wait = limiter.acquire(client_id(request))
    if wait > 0:
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded",
            headers={"Retry-After": str(max(1, math.ceil(wait)))},
        )

"""API key checks for the HTTP API.

Keys come from ``RAG_API_KEYS`` (comma-separated). When the variable is unset or empty
the API is open, which keeps local use and the offline tests simple. Clients send a key
as ``Authorization: Bearer <key>`` or ``X-API-Key: <key>``.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from functools import lru_cache

from fastapi import HTTPException, Request


@lru_cache(maxsize=1)
def get_api_keys() -> frozenset[str]:
    raw = os.environ.get("RAG_API_KEYS", "")
    return frozenset(key.strip() for key in raw.split(",") if key.strip())


def presented_key(request: Request) -> str | None:
    """The key a request carries, from ``Authorization: Bearer`` or ``X-API-Key``."""
    auth = request.headers.get("authorization", "")
    scheme, _, token = auth.partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    key = request.headers.get("x-api-key", "").strip()
    return key or None


def key_id(key: str) -> str:
    """Short, non-reversible id of a key for logs and rate-limit buckets."""
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def is_valid(key: str | None, keys: frozenset[str]) -> bool:
    if key is None:
        return False
    # Compare against every key so the time taken does not reveal which one matched.
    return any([hmac.compare_digest(key.encode(), known.encode()) for known in keys])


def require_api_key(request: Request) -> str | None:
    """FastAPI dependency: 401 unless the request carries a configured key.

    Returns the key id (``None`` when auth is off) and stores it on ``request.state``.
    """
    keys = get_api_keys()
    if not keys:
        request.state.key_id = None
        return None
    key = presented_key(request)
    if not is_valid(key, keys):
        raise HTTPException(
            status_code=401,
            detail="missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.key_id = key_id(key)
    return request.state.key_id

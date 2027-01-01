"""In-process answer cache: LRU with a time-to-live.

Support questions repeat a lot ("how many vacation days do I get?"), and with the Claude
backend every repeat costs a generation call. The key covers everything that changes the
answer: the normalised question, the conversation history, the source filter and a
fingerprint of the pipeline configuration. The index hashes are part of the fingerprint,
so a re-ingested document invalidates its answers without a manual flush.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


def normalise(question: str) -> str:
    return " ".join(question.lower().split()).rstrip("?!. ")


def cache_key(
    question: str, history: list[str] | None, sources: list[str] | None, fingerprint: str
) -> str:
    payload = {
        "q": normalise(question),
        "h": [normalise(h) for h in history or []],
        "s": sorted(sources or []),
        "f": fingerprint,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 3) if total else 0.0


class AnswerCache:
    def __init__(
        self, max_size: int = 256, ttl_s: float = 3600.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be at least 1")
        self.max_size = max_size
        self.ttl_s = ttl_s
        self.clock = clock
        self.stats = CacheStats()
        self._items: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._items.get(key)
            if item is None:
                self.stats.misses += 1
                return None
            stored_at, value = item
            if self.clock() - stored_at > self.ttl_s:
                del self._items[key]
                self.stats.expirations += 1
                self.stats.misses += 1
                return None
            self._items.move_to_end(key)
            self.stats.hits += 1
            return value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._items[key] = (self.clock(), value)
            self._items.move_to_end(key)
            while len(self._items) > self.max_size:
                self._items.popitem(last=False)
                self.stats.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def snapshot(self) -> dict:
        return {
            "size": len(self._items),
            "max_size": self.max_size,
            "ttl_s": self.ttl_s,
            "hits": self.stats.hits,
            "misses": self.stats.misses,
            "evictions": self.stats.evictions,
            "expirations": self.stats.expirations,
            "hit_rate": self.stats.hit_rate,
        }

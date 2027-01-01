import pytest

from rag.cache import AnswerCache, cache_key, normalise


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_normalise_ignores_case_spacing_and_trailing_punctuation():
    assert normalise("  How many  vacation days?") == normalise("how many vacation days")


def test_key_changes_with_history_sources_and_config():
    base = cache_key("q", None, None, "f1")
    assert cache_key("Q?", [], [], "f1") == base
    assert cache_key("q", ["earlier"], None, "f1") != base
    assert cache_key("q", None, ["a.md"], "f1") != base
    assert cache_key("q", None, None, "f2") != base
    assert cache_key("q", None, ["b.md", "a.md"], "f1") == cache_key("q", None, ["a.md", "b.md"], "f1")


def test_lru_evicts_the_least_recently_used():
    cache = AnswerCache(max_size=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # a is now the most recent
    cache.put("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1 and cache.get("c") == 3
    assert cache.stats.evictions == 1


def test_entries_expire_after_the_ttl():
    clock = Clock()
    cache = AnswerCache(ttl_s=10, clock=clock)
    cache.put("a", 1)
    clock.now = 10
    assert cache.get("a") == 1
    clock.now = 10.5
    assert cache.get("a") is None
    assert cache.stats.expirations == 1 and len(cache) == 0


def test_snapshot_reports_hit_rate():
    cache = AnswerCache()
    cache.put("a", 1)
    cache.get("a")
    cache.get("missing")
    snap = cache.snapshot()
    assert (snap["hits"], snap["misses"], snap["hit_rate"]) == (1, 1, 0.5)


def test_rejects_zero_size():
    with pytest.raises(ValueError):
        AnswerCache(max_size=0)


def test_an_empty_cache_is_still_truthy():
    # Callers write ``if cache:`` meaning "caching is on"; an empty cache must not read as off.
    assert AnswerCache()

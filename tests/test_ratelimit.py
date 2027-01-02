import pytest
from fastapi.testclient import TestClient

from rag import api, ratelimit, security
from rag.ratelimit import TokenBucketLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_bucket_allows_burst_then_blocks_and_refills():
    clock = Clock()
    limiter = TokenBucketLimiter(per_minute=60, burst=3, clock=clock)
    assert [limiter.acquire("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    wait = limiter.acquire("a")
    assert wait == pytest.approx(1.0)
    clock.now += 1.0
    assert limiter.acquire("a") == 0.0
    assert limiter.rejected == 1


def test_clients_have_separate_buckets():
    limiter = TokenBucketLimiter(per_minute=1, clock=Clock())
    assert limiter.acquire("a") == 0.0
    assert limiter.acquire("a") > 0
    assert limiter.acquire("b") == 0.0


def test_bucket_never_exceeds_capacity():
    clock = Clock()
    limiter = TokenBucketLimiter(per_minute=60, burst=2, clock=clock)
    clock.now += 3600
    assert [limiter.acquire("a") for _ in range(3)][-1] > 0


def test_old_clients_are_evicted():
    limiter = TokenBucketLimiter(per_minute=60, clock=Clock(), max_clients=2)
    for client in "abc":
        limiter.acquire(client)
    assert len(limiter._buckets) == 2


def test_rejects_non_positive_rate():
    with pytest.raises(ValueError):
        TokenBucketLimiter(per_minute=0)


@pytest.fixture
def limited(monkeypatch):
    monkeypatch.setenv("RAG_RATE_LIMIT", "2")
    ratelimit.get_limiter.cache_clear()
    yield
    monkeypatch.delenv("RAG_RATE_LIMIT")
    monkeypatch.delenv("RAG_API_KEYS", raising=False)
    ratelimit.get_limiter.cache_clear()
    security.get_api_keys.cache_clear()


def test_api_returns_429_with_retry_after(limited):
    client = TestClient(api.app)
    body = {"question": "How fast must a stolen laptop be reported?"}
    assert [client.post("/ask", json=body).status_code for _ in range(2)] == [200, 200]
    response = client.post("/ask", json=body)
    assert response.status_code == 429
    assert int(response.headers["retry-after"]) >= 1
    assert client.get("/metrics").json()["rate_limited"] == 1


def test_limit_is_per_api_key(limited, monkeypatch):
    monkeypatch.setenv("RAG_API_KEYS", "k1,k2")
    security.get_api_keys.cache_clear()
    client = TestClient(api.app)
    body = {"question": "How fast must a stolen laptop be reported?"}
    for _ in range(2):
        assert client.post("/ask", json=body, headers={"X-API-Key": "k1"}).status_code == 200
    assert client.post("/ask", json=body, headers={"X-API-Key": "k1"}).status_code == 429
    assert client.post("/ask", json=body, headers={"X-API-Key": "k2"}).status_code == 200

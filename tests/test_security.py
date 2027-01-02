import pytest
from fastapi.testclient import TestClient

from rag import api, security

client = TestClient(api.app)
QUESTION = {"question": "How fast must a stolen laptop be reported?"}


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv("RAG_API_KEYS", "key-one, key-two")
    security.get_api_keys.cache_clear()
    yield
    monkeypatch.delenv("RAG_API_KEYS")
    security.get_api_keys.cache_clear()


def test_api_is_open_without_configured_keys():
    security.get_api_keys.cache_clear()
    assert client.post("/ask", json=QUESTION).status_code == 200
    assert client.get("/health").json()["auth"] is False


def test_ask_requires_a_key_when_configured(keys):
    response = client.post("/ask", json=QUESTION)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert client.post("/ask", json=QUESTION, headers={"X-API-Key": "wrong"}).status_code == 401


def test_bearer_and_x_api_key_are_accepted(keys):
    assert client.post("/ask", json=QUESTION, headers={"Authorization": "Bearer key-one"}).status_code == 200
    assert client.post("/ask", json=QUESTION, headers={"X-API-Key": "key-two"}).status_code == 200


def test_feedback_requires_a_key(keys):
    body = {"request_id": "x", "rating": "up"}
    assert client.post("/feedback", json=body).status_code == 401


def test_health_and_ui_stay_open(keys):
    assert client.get("/health").json()["auth"] is True
    assert client.get("/").status_code == 200


def test_key_id_is_short_and_stable():
    assert security.key_id("key-one") == security.key_id("key-one")
    assert security.key_id("key-one") != security.key_id("key-two")
    assert len(security.key_id("key-one")) == 12
    assert "key-one" not in security.key_id("key-one")

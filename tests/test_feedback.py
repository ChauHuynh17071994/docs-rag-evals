import json

import pytest
from fastapi.testclient import TestClient

from rag import api
from rag.feedback import FeedbackStore, RecentAnswers, load, summarise

client = TestClient(api.app)


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "fb" / "feedback.jsonl"
    monkeypatch.setenv("RAG_FEEDBACK_PATH", str(path))
    api.get_feedback_store.cache_clear()
    yield path
    api.get_feedback_store.cache_clear()


def test_feedback_is_tied_to_the_answer_that_was_shown(store):
    asked = client.post(
        "/ask",
        json={"question": "How fast must a stolen laptop be reported?"},
        headers={"X-Request-ID": "fb-1"},
    )
    assert asked.status_code == 200
    response = client.post("/feedback", json={"request_id": "fb-1", "rating": "down", "comment": "too short"})
    assert response.status_code == 200 and response.json()["status"] == "recorded"
    (entry,) = [json.loads(line) for line in store.read_text(encoding="utf-8").splitlines()]
    assert entry["question"] == "How fast must a stolen laptop be reported?"
    assert entry["rating"] == "down" and entry["comment"] == "too short"
    assert entry["citations"] == ["it-security.md#1"] and entry["refused"] is False
    assert client.get("/metrics").json()["feedback_down"] >= 1


def test_feedback_for_an_unknown_request_or_bad_rating_is_rejected(store):
    assert client.post("/feedback", json={"request_id": "never-asked", "rating": "up"}).status_code == 404
    assert client.post("/feedback", json={"request_id": "x", "rating": "meh"}).status_code == 422
    assert not store.exists()


def test_recent_answers_are_bounded():
    recent = RecentAnswers(max_size=2)
    for rid in ("a", "b", "c"):
        recent.add(rid, {"question": rid})
    assert recent.get("a") is None and recent.get("c") == {"question": "c"}


def test_store_validates_and_load_skips_broken_lines(tmp_path):
    path = tmp_path / "f.jsonl"
    store = FeedbackStore(path)
    with pytest.raises(ValueError):
        store.append({"rating": "sideways"})
    store.append({"rating": "up", "question": "q1", "refused": False})
    path.write_text(path.read_text(encoding="utf-8") + '{"rating": "do', encoding="utf-8")
    assert [r["question"] for r in load(path)] == ["q1"]
    assert load(tmp_path / "missing.jsonl") == []


def test_summarise_rates_and_most_downvoted():
    rows = [
        {"rating": "up", "question": "A?", "refused": False},
        {"rating": "down", "question": "B?", "refused": False, "comment": "wrong number"},
        {"rating": "down", "question": "b? ", "refused": True},
        {"rating": "up", "question": "C?", "refused": True},
    ]
    summary = summarise(rows)
    assert (summary["n"], summary["up"], summary["down"]) == (4, 2, 2)
    assert summary["helpful_rate"] == 0.5
    assert summary["helpful_rate_answered"] == 0.5 and summary["helpful_rate_refused"] == 0.5
    assert summary["most_downvoted"] == [{"question": "b?", "down": 2}]
    assert summary["comments"] == ["wrong number"]
    assert summarise([])["helpful_rate"] is None

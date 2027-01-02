import json

import pytest
from fastapi.testclient import TestClient

from rag import api
from rag.feedback import FeedbackStore, RecentAnswers, export_candidates, load, summarise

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


def _rows():
    return [
        {"question": "Can I bring my dog?", "rating": "down", "comment": "no answer", "refused": True},
        {"question": "can I bring my  dog?", "rating": "down", "refused": True, "answer": "I don't know"},
        {"question": "What is the daily allowance for trips abroad?", "rating": "down", "refused": False},
        {"question": "Who approves travel?", "rating": "down", "refused": False, "citations": ["x#1"]},
        {"question": "Who approves travel?", "rating": "up", "refused": False},
    ]


def test_export_groups_downvotes_and_skips_known_questions():
    rows = export_candidates(_rows(), known_questions=["What is the daily allowance for trips abroad?"])
    assert [r["question"] for r in rows] == ["Can I bring my dog?", "Who approves travel?"]
    first = rows[0]
    assert first["id"] == "fb01" and first["gold"] == [] and first["expect"] == []
    assert first["review"]["downvotes"] == 2
    assert first["review"]["comments"] == ["no answer"]
    assert first["review"]["answer"] == "I don't know"
    assert rows[1]["review"]["citations"] == ["x#1"]


def test_cli_feedback_export_writes_json_lines(tmp_path, capsys):
    from rag.cli import main

    source = tmp_path / "feedback.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in _rows()), encoding="utf-8")
    out = tmp_path / "candidates.jsonl"
    assert main(["feedback", "--path", str(source), "--export", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    # The daily-allowance question is already in evals/dataset.jsonl.
    assert [r["id"] for r in rows] == ["fb01", "fb02"]
    assert "wrote 2 candidate eval rows" in capsys.readouterr().err

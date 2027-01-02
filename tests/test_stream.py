import json

from fastapi.testclient import TestClient

from rag import api

client = TestClient(api.app)
QUESTION = "How fast must a stolen laptop be reported?"


def parse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_stream_sends_context_deltas_and_done():
    response = client.post("/ask/stream", json={"question": QUESTION}, headers={"X-Request-ID": "st-1"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse(response.text)
    kinds = [kind for kind, _ in events]
    assert kinds[0] == "context" and kinds[-1] == "done"
    assert kinds.count("delta") > 3
    streamed = "".join(data["text"] for kind, data in events if kind == "delta").strip()
    done = events[-1][1]
    assert streamed == done["answer"]
    assert "2 hours" in done["answer"] and done["citations"] == ["it-security.md#1"]
    assert done["request_id"] == "st-1" and "generate_ms" in done["timings"]
    assert events[0][1]["retrieved"] == done["retrieved"]


def test_stream_matches_ask():
    streamed = parse(client.post("/ask/stream", json={"question": QUESTION}).text)[-1][1]
    plain = client.post("/ask", json={"question": QUESTION}).json()
    for field in ("answer", "citations", "retrieved", "refused", "grounded"):
        assert streamed[field] == plain[field]


def test_stream_refusal_is_one_delta():
    events = parse(client.post("/ask/stream", json={"question": "zebra quantum saxophone"}).text)
    assert [kind for kind, _ in events] == ["context", "delta", "done"]
    assert events[-1][1]["refused"] is True
    assert events[-1][1]["refusal_reason"] == "weak_evidence"


def test_stream_rejects_unknown_source_before_streaming():
    response = client.post("/ask/stream", json={"question": QUESTION, "sources": ["nope.md"]})
    assert response.status_code == 400


def test_streamed_answer_can_get_feedback(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_FEEDBACK_PATH", str(tmp_path / "fb.jsonl"))
    api.get_feedback_store.cache_clear()
    try:
        client.post("/ask/stream", json={"question": QUESTION}, headers={"X-Request-ID": "st-fb"})
        assert client.post("/feedback", json={"request_id": "st-fb", "rating": "up"}).status_code == 200
    finally:
        api.get_feedback_store.cache_clear()


def test_stream_uses_and_fills_the_cache(monkeypatch):
    monkeypatch.setenv("RAG_CACHE_SIZE", "8")
    api.get_cache.cache_clear()
    try:
        first = parse(client.post("/ask/stream", json={"question": QUESTION}).text)
        second = parse(client.post("/ask/stream", json={"question": QUESTION}).text)
        assert first[-1][1]["cached"] is False
        assert [kind for kind, _ in second] == ["context", "delta", "done"]
        assert second[-1][1]["cached"] is True
        assert second[-1][1]["answer"] == first[-1][1]["answer"]
        # A plain /ask for the same question is served from what the stream stored.
        assert client.post("/ask", json={"question": QUESTION}).json()["cached"] is True
    finally:
        api.get_cache.cache_clear()


def test_ui_streams_and_sends_the_api_key():
    page = client.get("/").text
    assert 'fetch("ask/stream"' in page
    assert 'h["X-API-Key"] = key' in page
    assert 'id="keyrow"' in page

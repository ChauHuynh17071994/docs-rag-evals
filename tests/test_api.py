from fastapi.testclient import TestClient

from rag.api import app

client = TestClient(app)


def test_health():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0


def test_ask_returns_grounded_answer():
    body = client.post("/ask", json={"question": "How fast must a stolen laptop be reported?"}).json()
    assert "2 hours" in body["answer"]
    assert body["grounded"] is True
    assert body["citations"] == ["it-security.md#1"]


def test_ask_validates_input():
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_health_reports_retriever():
    assert client.get("/health").json()["retriever"] == "bm25"


def test_pipeline_loads_prebuilt_index_and_rewriter(tmp_path, monkeypatch):
    from rag import api
    from rag.index import Index

    path = tmp_path / "index.json"
    Index.from_folder("data/docs").save(path)
    monkeypatch.setenv("RAG_INDEX", str(path))
    monkeypatch.setenv("RAG_REWRITE", "glossary")
    api.get_pipeline.cache_clear()
    try:
        pipeline = api.get_pipeline()
        assert len(pipeline.index.chunks) == len(Index.from_folder("data/docs").chunks)
        assert pipeline.rewriter is not None and pipeline.rewriter.name == "glossary"
    finally:
        api.get_pipeline.cache_clear()


def test_ask_returns_request_id_timings_and_usage():
    response = client.post(
        "/ask",
        json={"question": "How fast must a stolen laptop be reported?"},
        headers={"X-Request-ID": "test-req-1"},
    )
    body = response.json()
    assert response.headers["X-Request-ID"] == "test-req-1"
    assert body["request_id"] == "test-req-1"
    assert {"rewrite_ms", "retrieve_ms", "generate_ms"} <= set(body["timings"])
    assert body["usage"]["cost_usd"] == 0.0
    assert isinstance(body["usage"]["input_tokens"], int)  # token counts stay integers in JSON


def test_requests_are_logged_as_json():
    import io
    import json
    import logging

    from rag.observability import JsonFormatter

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("rag")
    logger.addHandler(handler)
    try:
        client.get("/health", headers={"X-Request-ID": "log-check"})
    finally:
        logger.removeHandler(handler)
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    request_log = next(r for r in lines if r["msg"] == "request")
    assert request_log["request_id"] == "log-check"
    assert request_log["path"] == "/health"
    assert request_log["status"] == 200
    assert request_log["duration_ms"] >= 0


def test_ui_is_served_at_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert 'fetch("ask/stream"' in response.text
    assert 'id="source"' in response.text and "refusal_reason" in response.text
    assert all(key in response.text for key in ("history", "condensed_question", "flagged_chunks"))
    assert 'fetch("feedback"' in response.text and "request_id" in response.text


def test_chunk_endpoint():
    body = client.get("/chunks/it-security.md#1".replace("#", "%23")).json()
    assert body["id"] == "it-security.md#1"
    assert "2 hours" in body["text"]
    assert client.get("/chunks/nope.md%230").status_code == 404


def test_ask_reports_coverage_and_low_coverage_refusal(monkeypatch):
    from rag import api

    question = {"question": "Which pension provider does Northwind use?"}
    api.get_pipeline.cache_clear()
    loose = client.post("/ask", json=question).json()
    assert loose["refused"] is False and loose["coverage"] == 0.25

    monkeypatch.setenv("RAG_MIN_COVERAGE", "0.3")
    api.get_pipeline.cache_clear()
    try:
        assert client.get("/health").json()["min_coverage"] == 0.3
        strict = client.post("/ask", json=question).json()
        assert strict["refused"] is True and strict["refusal_reason"] == "low_coverage"
    finally:
        api.get_pipeline.cache_clear()


def test_weak_evidence_refusal_reason():
    body = client.post("/ask", json={"question": "What is the CEO's salary?"}).json()
    assert body["refused"] is True and body["refusal_reason"] == "weak_evidence"


def test_ask_with_sources_filter_and_unknown_source():
    body = client.post(
        "/ask", json={"question": "How fast must a stolen laptop be reported?", "sources": ["it-security.md"]}
    ).json()
    assert body["citations"] == ["it-security.md#1"]
    assert all(cid.startswith("it-security.md") for cid in body["retrieved"])
    bad = client.post("/ask", json={"question": "Laptop theft?", "sources": ["missing.md"]})
    assert bad.status_code == 400 and "missing.md" in bad.json()["detail"]
    assert "it-security.md" in client.get("/health").json()["sources"]


def test_ask_condenses_a_follow_up_with_history():
    first = "What is the daily allowance for trips abroad?"
    alone = client.post("/ask", json={"question": "And for domestic trips?"}).json()
    body = client.post("/ask", json={"question": "And for domestic trips?", "history": [first]}).json()
    assert alone["condensed_question"] is None
    assert "allowance" in body["condensed_question"]
    assert "travel-policy.md#2" in body["retrieved"]
    assert "26 euros" in body["answer"]
    assert "condense_ms" in body["timings"]


def test_answer_cache_serves_repeats_and_counts_hits(monkeypatch):
    from rag import api

    monkeypatch.setenv("RAG_CACHE_SIZE", "8")
    api.get_cache.cache_clear()
    try:
        assert client.get("/health").json()["cache_size"] == 8
        question = "How fast must a stolen laptop be reported?"
        first = client.post("/ask", json={"question": question}).json()
        again = client.post("/ask", json={"question": "  how fast must a STOLEN laptop be reported"}).json()
        other = client.post("/ask", json={"question": question, "sources": ["travel-policy.md"]}).json()
        assert first["cached"] is False and again["cached"] is True and other["cached"] is False
        assert again["answer"] == first["answer"] and again["citations"] == first["citations"]
        assert set(again["timings"]) == {"cache_ms"} and again["usage"]["cost_usd"] == 0.0
        cache = client.get("/metrics").json()["cache"]
        assert (cache["hits"], cache["misses"], cache["size"]) == (1, 2, 2)
    finally:
        api.get_cache.cache_clear()


def test_cache_is_off_by_default_and_metrics_count_answers():
    from rag import api

    api.get_cache.cache_clear()
    before = client.get("/metrics").json()
    assert before["cache"] is None
    client.post("/ask", json={"question": "What is the CEO's salary?"})
    after = client.get("/metrics").json()
    assert after["answers"] == before["answers"] + 1
    assert after["refusals"] == before["refusals"] + 1


def test_fingerprint_changes_with_configuration():
    from rag.index import Index
    from rag.llm import get_llm
    from rag.pipeline import RagPipeline

    index = Index.from_folder("data/docs")
    base = RagPipeline(index, get_llm("extractive"))
    assert base.fingerprint() == RagPipeline(index, get_llm("extractive")).fingerprint()
    assert base.fingerprint() != RagPipeline(index, get_llm("extractive"), k=2).fingerprint()
    assert base.fingerprint() != RagPipeline(index, get_llm("extractive"), min_coverage=0.3).fingerprint()

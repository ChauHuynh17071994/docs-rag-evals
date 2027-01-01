import json

from rag.cli import main


def test_ask_with_hybrid_retriever_prints_answer_object(capsys):
    code = main(["--retriever", "hybrid", "ask", "--json", "What is the minimum password length?"])
    body = json.loads(capsys.readouterr().out)
    assert code == 0
    assert body["meta"]["retriever"] == "hybrid"
    assert body["citations"] == ["it-security.md#0"]


def test_retriever_defaults_to_env(monkeypatch, capsys):
    monkeypatch.setenv("RAG_RETRIEVER", "dense")
    main(["ask", "--json", "How quickly must a stolen laptop be reported?"])
    assert json.loads(capsys.readouterr().out)["meta"]["retriever"] == "dense"


def test_rerank_flag_is_recorded(capsys):
    main(["--rerank", "ask", "--json", "What is the maximum hotel rate in a capital city?"])
    assert json.loads(capsys.readouterr().out)["meta"]["reranker"] == "lexical"


def test_explain_shows_the_single_term_behind_a_wrong_answer(capsys):
    """u04 is answered only because "northwind" (the company name) matches the corpus intro."""
    assert main(["-k", "1", "explain", "Which pension provider does Northwind use?"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("travel-policy.md#0")
    assert "northwind" in out and "pension          idf= 0.00 tf=0" in out


def test_bm25_explain_sums_to_the_score():
    from rag.index import Index

    index = Index.from_folder("data/docs")
    query = "daily allowance abroad"
    hit = index.search(query, 1)[0]
    total = sum(row[3] for row in index.explain(query, hit.chunk.id))
    assert abs(total - hit.score) < 1e-9


def test_ask_source_flag_and_unknown_source(capsys):
    assert main(["ask", "--json", "--source", "leave-policy.md", "How many days of annual leave?"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert all(cid.startswith("leave-policy.md") for cid in body["retrieved"])
    assert main(["ask", "--source", "nope.md", "anything"]) == 2


def test_chat_keeps_the_conversation(monkeypatch, capsys):
    import io

    questions = "What is the daily allowance for trips abroad?\nAnd for domestic trips?\n"
    monkeypatch.setattr("sys.stdin", io.StringIO(questions))
    assert main(["chat"]) == 0
    out = capsys.readouterr().out
    assert "52 euros" in out and "26 euros" in out
    assert "(as: And for domestic trips? daily allowance abroad)" in out


def test_ask_history_flag_and_condense_off(capsys):
    args = ["ask", "--json", "--history", "Who approves a purchase of 20,000 euros?", "And above 50,000?"]
    main(args)
    assert "condensed_question" in json.loads(capsys.readouterr().out)["meta"]
    main(["--condense", "none", *args])
    assert "condensed_question" not in json.loads(capsys.readouterr().out)["meta"]


def test_ingest_pack_writes_fewer_chunks(tmp_path, capsys):
    from rag.cli import main
    from rag.index import Index

    out = tmp_path / "packed.json"
    assert main(["ingest", "--out", str(out), "--pack"]) == 0
    assert len(Index.load(out).chunks) < len(Index.from_folder("data/docs").chunks)


def test_feedback_summary(tmp_path, capsys):
    import json

    from rag.cli import main

    path = tmp_path / "feedback.jsonl"
    assert main(["feedback", "--path", str(path)]) == 0
    assert "no feedback" in capsys.readouterr().out
    rows = [
        {"rating": "up", "question": "Laptop theft?", "refused": False},
        {"rating": "down", "question": "Parking fee?", "refused": True, "comment": "we have a policy"},
        {"rating": "down", "question": "parking fee?", "refused": True},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert main(["feedback", "--path", str(path)]) == 0
    out = capsys.readouterr().out
    assert "ratings: 3 (1 up, 2 down)" in out
    assert "100.0% answered, 0.0% refused" in out
    assert "2  parking fee?" in out and "comment: we have a policy" in out
    assert main(["feedback", "--path", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["helpful_rate"] == 0.333

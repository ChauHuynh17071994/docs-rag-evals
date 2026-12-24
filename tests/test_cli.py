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

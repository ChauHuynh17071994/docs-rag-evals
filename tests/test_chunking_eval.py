from evals.chunking import ablate, evaluate_size, is_evidence, to_markdown
from evals.run_eval import load_dataset


def test_is_evidence_needs_every_phrase():
    assert is_evidence("The allowance is 52 euros per day.", ["52 euros"])
    assert not is_evidence("The allowance is 52 euros.", ["52 euros", "per night"])
    assert not is_evidence("anything", [])


def test_default_size_matches_the_main_eval_recall():
    # At 800 characters the chunks are the ones the gold labels were written against,
    # so evidence recall should agree with the gold-based recall@k of the main eval.
    metrics = evaluate_size("data/docs", load_dataset("evals/dataset.jsonl"), 800)
    assert metrics["chunks"] == 20
    assert metrics["evidence_recall"] >= 0.85


def test_smaller_chunks_mean_more_chunks_and_a_row_per_config():
    results = ablate("data/docs", "evals/dataset.jsonl", sizes=(100, 800), retrievers=("bm25",))
    (_, _, small), (_, _, large) = results
    assert small["chunks"] > large["chunks"]
    assert small["avg_chars"] < large["avg_chars"]
    table = to_markdown(results)
    assert table.splitlines()[0].startswith("| retriever | max_chars | chunks")
    assert len(table.splitlines()) == 4


def test_packing_reduces_the_chunk_count_at_large_sizes():
    results = ablate(
        "data/docs", "evals/dataset.jsonl", sizes=(800,), retrievers=("bm25",), packing=(False, True)
    )
    (plain_name, _, plain), (packed_name, _, packed) = results
    assert (plain_name, packed_name) == ("bm25", "bm25 + pack")
    assert packed["chunks"] < plain["chunks"]

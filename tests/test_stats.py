from evals.run_eval import evaluate, load_dataset
from evals.stats import bootstrap_ci
from rag.index import Index
from rag.llm import ExtractiveLLM
from rag.pipeline import RagPipeline


def test_interval_contains_the_mean_and_is_deterministic():
    values = [1] * 26 + [0] * 3
    lo, hi = bootstrap_ci(values)
    assert lo <= sum(values) / len(values) <= hi
    assert lo < hi
    assert bootstrap_ci(values) == (lo, hi)


def test_degenerate_samples():
    assert bootstrap_ci([]) == (0.0, 0.0)
    assert bootstrap_ci([1, 1, 1]) == (1.0, 1.0)


def test_interval_narrows_with_more_data():
    small = bootstrap_ci([1, 0] * 10)
    large = bootstrap_ci([1, 0] * 200)
    assert (large[1] - large[0]) < (small[1] - small[0])


def test_eval_result_carries_intervals_for_rate_metrics():
    data = load_dataset("evals/dataset.jsonl")
    result = evaluate(RagPipeline(Index.from_folder("data/docs"), ExtractiveLLM()), data)
    for name in ("recall@k", "mrr", "refusal_acc"):
        lo, hi = result["ci"][name]
        assert lo <= result["metrics"][name] <= hi

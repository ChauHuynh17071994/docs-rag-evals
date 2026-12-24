import copy
import json

from evals.diff import diff, main, to_markdown
from evals.run_eval import evaluate, load_dataset
from rag.index import Index
from rag.llm import ExtractiveLLM
from rag.pipeline import RagPipeline
from rag.rewrite import GlossaryRewriter


def _report(rewriter=None):
    data = load_dataset("evals/dataset.jsonl")
    return evaluate(RagPipeline(Index.from_folder("data/docs"), ExtractiveLLM(), rewriter=rewriter), data)


def test_identical_reports_have_no_flips():
    report = _report()
    result = diff(report, report)
    assert result["flips"] == [] and result["regressions"] == 0
    assert all(v == 0 for v in result["deltas"].values())
    assert "No per-question changes." in to_markdown(result, report, report)


def test_rewrite_fixes_short_queries_without_regressions():
    before, after = _report(), _report(GlossaryRewriter())
    result = diff(before, after)
    assert result["deltas"]["recall@k"] > 0
    fixed = {f["id"] for f in result["flips"] if f["fixed"]}
    assert any(qid.startswith("s") for qid in fixed)
    assert result["regressions"] == 0


def test_a_regression_is_reported_and_fails_the_cli(tmp_path):
    before = _report()
    after = copy.deepcopy(before)
    row = next(r for r in after["rows"] if r["answerable"] and r["hit"])
    row["hit"] = False
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps(before))
    new.write_text(json.dumps(after))
    assert diff(before, after)["flips"] == [{"id": row["id"], "check": "hit", "fixed": False}]
    assert main([str(old), str(new)]) == 0
    assert main([str(old), str(new), "--fail-on-regression"]) == 1


def test_added_and_removed_questions_are_listed():
    before = _report()
    after = copy.deepcopy(before)
    after["rows"] = after["rows"][1:]
    result = diff(before, after)
    assert result["removed"] == [before["rows"][0]["id"]]
    assert "Questions removed" in to_markdown(result, before, after)


def test_snapshot_is_compact_and_diffs_like_the_full_report():
    from evals.diff import snapshot

    report = _report()
    compact = snapshot(report)
    assert "answer" not in compact["rows"][0] and "avg_latency_ms" not in compact["metrics"]
    assert diff(compact, report)["flips"] == []


def test_committed_baseline_has_no_regressions():
    """The default offline config must not lose any question the baseline gets right."""
    from evals.diff import load

    result = diff(load("evals/baseline.json"), _report())
    assert result["regressions"] == 0, result["flips"]

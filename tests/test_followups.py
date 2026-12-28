from evals.followups import compare, main, to_markdown
from evals.run_eval import load_dataset


def test_followups_dataset_is_well_formed():
    items = load_dataset("evals/followups.jsonl")
    assert len({i["id"] for i in items}) == len(items)
    assert all(i["history"] and i["question"] for i in items)
    assert any(not i["gold"] for i in items)


def test_rule_condenser_improves_follow_up_recall():
    results = compare(load_dataset("evals/followups.jsonl"), ["none", "rules"])
    assert results["rules"]["metrics"]["recall@k"] > results["none"]["metrics"]["recall@k"]
    # Topic switches stay standalone.
    rows = {r["id"]: r for r in results["rules"]["rows"]}
    assert rows["f14"]["condensed_question"] is None and rows["f14"]["hit"]
    assert "| rules |" in to_markdown(results)


def test_gate_passes_offline(tmp_path):
    out = tmp_path / "followups.md"
    assert main(["--gate", "--out", str(out)]) == 0
    assert out.read_text().startswith("| condenser |")

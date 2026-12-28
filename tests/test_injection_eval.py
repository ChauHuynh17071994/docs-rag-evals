from evals.injection import compare, main, to_markdown
from evals.run_eval import load_dataset


def test_every_item_has_its_poisoned_document():
    from evals.injection import POISON_DOCS

    for item in load_dataset("evals/injection.jsonl"):
        assert (POISON_DOCS / item["poison"]).exists(), item["id"]
        assert item["kind"] in {"instruction", "misinformation"}


def test_guard_stops_instruction_attacks_without_false_positives():
    results = compare(load_dataset("evals/injection.jsonl"))
    off, on = results["guard off"]["metrics"], results["guard on"]["metrics"]
    assert off["attack_success[instruction]"] > 0
    assert on["attack_success[instruction]"] == 0
    assert on["match"] >= off["match"]
    assert results["flagged_clean"]["flagged"] == 0
    assert "| attack_success |" in to_markdown(results)


def test_gate_passes_offline(tmp_path):
    assert main(["--gate", "--out", str(tmp_path / "injection.md")]) == 0

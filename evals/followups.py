"""Follow-up question eval: the same conversations with and without a condenser.

Each item in ``evals/followups.jsonl`` has the earlier questions of a conversation
(``history``) and the follow-up to answer. Items with an empty ``gold`` are follow-ups
the documents cannot answer; two items switch topic, to check that condensing does not
drag the previous topic into a standalone question.

    python -m evals.followups                     # none vs rules, Markdown table on stdout
    python -m evals.followups --out followups.md --gate

Metrics per condenser: recall@k and answer_match over answerable follow-ups, and
refusal_acc over all items (refuse exactly the unanswerable ones).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag.conversation import get_condenser
from rag.index import Index
from rag.llm import get_llm
from rag.pipeline import RagPipeline

from .run_eval import load_dataset

# CI gate for the offline backend with the rule condenser.
THRESHOLDS = {"recall@k": 0.9, "answer_match": 0.6}


def evaluate(pipeline: RagPipeline, dataset: list[dict]) -> dict:
    rows = []
    for item in dataset:
        answer = pipeline.ask(item["question"], history=item["history"])
        gold = set(item["gold"])
        text = answer.text.lower()
        rows.append(
            {
                "id": item["id"],
                "answerable": bool(gold),
                "hit": bool(gold & set(answer.retrieved)),
                "match": bool(gold) and all(p.lower() in text for p in item["expect"]),
                "refusal_ok": answer.refused != bool(gold),
                "condensed_question": answer.meta.get("condensed_question"),
                "answer": answer.text,
            }
        )
    answerable = [r for r in rows if r["answerable"]]

    def mean(values: list[bool]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    metrics = {
        "n": len(rows),
        "n_answerable": len(answerable),
        "recall@k": mean([r["hit"] for r in answerable]),
        "answer_match": mean([r["match"] for r in answerable]),
        "refusal_acc": mean([r["refusal_ok"] for r in rows]),
    }
    return {"metrics": metrics, "rows": rows}


def compare(dataset: list[dict], condensers: list[str], docs: str = "data/docs", backend: str | None = None):
    index = Index.from_folder(docs)
    llm = get_llm(backend)
    return {
        name: evaluate(RagPipeline(index, llm, condenser=get_condenser(name)), dataset) for name in condensers
    }


def to_markdown(results: dict) -> str:
    names = ["recall@k", "answer_match", "refusal_acc"]
    lines = ["| condenser | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for condenser, result in results.items():
        m = result["metrics"]
        lines.append(f"| {condenser} | " + " | ".join(f"{m[n]:.3f}" for n in names) + " |")
    first = next(iter(results.values()))
    lines.append("")
    lines.append(f"{first['metrics']['n']} follow-ups, {first['metrics']['n_answerable']} answerable.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="evals/followups.jsonl")
    parser.add_argument("--docs", default="data/docs")
    parser.add_argument("--backend", choices=["extractive", "claude"])
    parser.add_argument("--condensers", default="none,rules", help="comma-separated: none, rules, claude")
    parser.add_argument("--out", help="write the Markdown table here")
    parser.add_argument("--report", help="write the full JSON results here")
    parser.add_argument("--gate", action="store_true", help="exit 1 if the rules condenser misses THRESHOLDS")
    args = parser.parse_args(argv)

    results = compare(load_dataset(args.dataset), args.condensers.split(","), args.docs, args.backend)
    table = to_markdown(results)
    print(table, end="")
    if args.out:
        Path(args.out).write_text(table, encoding="utf-8")
    if args.report:
        Path(args.report).write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.gate and "rules" in results:
        metrics = results["rules"]["metrics"]
        failed = {k: metrics[k] for k, floor in THRESHOLDS.items() if metrics[k] < floor}
        if failed:
            print(f"gate failed: {failed} (thresholds {THRESHOLDS})", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

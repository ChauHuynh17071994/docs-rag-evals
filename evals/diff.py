"""Compare two eval reports: metric deltas and per-question flips.

Usage::

    python -m evals.diff baseline.json eval_report.json
    python -m evals.diff baseline.json eval_report.json --out diff.md --fail-on-regression
    python -m evals.diff --snapshot eval_report.json evals/baseline.json   # refresh baseline

A "flip" is a question whose outcome changed between the two runs: a retrieval hit that
became a miss, a correct refusal that became an answer, and so on. Aggregate metrics can
stay flat while two questions trade places; the flips show that.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Per-question outcomes to compare. Only meaningful ones: "hit"/"match" for answerable
# questions, "refusal_ok" for all of them.
CHECKS = ("hit", "match", "cites_gold", "refusal_ok")
METRICS = ("recall@k", "mrr", "answer_match", "citation_valid", "cites_gold", "refusal_acc")


def snapshot(report: dict) -> dict:
    """Compact, deterministic form of a report: metrics and per-question outcomes only.

    Latencies and answer texts are dropped so the committed baseline only changes when an
    outcome changes.
    """
    keys = ("id", "answerable", "answered", *CHECKS)
    metrics = {name: report["metrics"][name] for name in METRICS if name in report["metrics"]}
    return {
        "backend": report["backend"],
        "k": report["k"],
        "metrics": metrics,
        "rows": [{key: row[key] for key in keys} for row in report["rows"]],
    }


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _applies(check: str, row: dict) -> bool:
    if check == "refusal_ok":
        return True
    if check == "cites_gold":
        return row["answerable"] and row["answered"]
    return row["answerable"]


def diff(old: dict, new: dict) -> dict:
    old_rows = {r["id"]: r for r in old["rows"]}
    new_rows = {r["id"]: r for r in new["rows"]}
    flips = []
    for qid in sorted(old_rows.keys() & new_rows.keys()):
        before, after = old_rows[qid], new_rows[qid]
        for check in CHECKS:
            if not (_applies(check, before) and _applies(check, after)):
                continue
            if bool(before[check]) != bool(after[check]):
                flips.append({"id": qid, "check": check, "fixed": bool(after[check])})
    deltas = {
        name: round(new["metrics"].get(name, 0.0) - old["metrics"].get(name, 0.0), 3)
        for name in METRICS
        if name in old["metrics"] or name in new["metrics"]
    }
    return {
        "deltas": deltas,
        "flips": flips,
        "added": sorted(new_rows.keys() - old_rows.keys()),
        "removed": sorted(old_rows.keys() - new_rows.keys()),
        "regressions": sum(not f["fixed"] for f in flips),
    }


def to_markdown(result: dict, old: dict, new: dict) -> str:
    lines = ["| metric | before | after | delta |", "|---|---|---|---|"]
    for name, delta in result["deltas"].items():
        sign = "+" if delta > 0 else ""
        lines.append(
            f"| {name} | {old['metrics'].get(name, '—')} | {new['metrics'].get(name, '—')} | {sign}{delta} |"
        )
    lines.append("")
    if result["flips"]:
        lines += ["| question | check | change |", "|---|---|---|"]
        for flip in result["flips"]:
            change = "✅ fixed" if flip["fixed"] else "❌ regressed"
            lines.append(f"| {flip['id']} | {flip['check']} | {change} |")
    else:
        lines.append("No per-question changes.")
    for key in ("added", "removed"):
        if result[key]:
            lines += ["", f"Questions {key}: {', '.join(result[key])}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("old", help="baseline eval report (JSON)")
    parser.add_argument("new", help="new eval report (JSON), or the output path with --snapshot")
    parser.add_argument(
        "--snapshot", action="store_true", help="write a compact baseline of OLD to NEW and exit"
    )
    parser.add_argument("--out", help="also write the Markdown diff to this file")
    parser.add_argument(
        "--fail-on-regression", action="store_true", help="exit 1 if any question regressed"
    )
    args = parser.parse_args(argv)

    if args.snapshot:
        Path(args.new).write_text(json.dumps(snapshot(load(args.old)), indent=1) + "\n", encoding="utf-8")
        print(f"Wrote baseline -> {args.new}")
        return 0

    old, new = load(args.old), load(args.new)
    result = diff(old, new)
    text = to_markdown(result, old, new)
    print(text, end="")
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 1 if args.fail_on_regression and result["regressions"] else 0


if __name__ == "__main__":
    sys.exit(main())

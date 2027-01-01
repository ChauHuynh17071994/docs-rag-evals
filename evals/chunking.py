"""Chunk-size ablation: how retrieval and answers change with the chunk length.

The gold labels in ``evals/dataset.jsonl`` are chunk ids at the default size (800
characters), so they mean nothing once the documents are chunked differently. This
ablation uses a size-independent definition of evidence instead: a retrieved chunk is
*evidence* when its text contains every expected phrase of the question.

Metrics per (retriever, max_chars):

- ``chunks``            number of chunks in the index
- ``avg_chars``         mean chunk length
- ``evidence_recall``   answerable questions with an evidence chunk among the top k
- ``evidence_mrr``      reciprocal rank of the first evidence chunk
- ``answer_match``      answer contains every expected phrase
- ``refusal_acc``       refuses unanswerable questions and answers the others

Usage::

    python -m evals.chunking                   # default sizes, bm25 and hybrid
    python -m evals.chunking --pack            # also merge short sections up to max_chars
    python -m evals.chunking --sizes 300 600 --out chunking.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag.index import Index
from rag.llm import get_llm
from rag.pipeline import RagPipeline

from .run_eval import load_dataset

SIZES = (100, 200, 400, 800)
RETRIEVERS = ("bm25", "hybrid")
COLUMNS = ["chunks", "avg_chars", "evidence_recall", "evidence_mrr", "answer_match", "refusal_acc"]


def is_evidence(text: str, expect: list[str]) -> bool:
    lowered = text.lower()
    return bool(expect) and all(p.lower() in lowered for p in expect)


def evaluate_size(
    docs: str,
    dataset: list[dict],
    max_chars: int,
    retriever: str = "bm25",
    k: int = 4,
    backend=None,
    pack: bool = False,
) -> dict:
    index = Index.from_folder(docs, max_chars=max_chars, pack=pack, retriever=retriever)
    pipeline = RagPipeline(index, get_llm(backend), k=k)
    hits, rrs, matches, refusals = [], [], [], []
    for item in dataset:
        answer = pipeline.ask(item["question"])
        answerable = bool(item["gold"])
        refusals.append(answer.refused != answerable)
        if not answerable:
            continue
        rank = next(
            (
                i + 1
                for i, cid in enumerate(answer.retrieved)
                if is_evidence(index.get(cid).text, item["expect"])
            ),
            None,
        )
        hits.append(rank is not None)
        rrs.append(1 / rank if rank else 0.0)
        matches.append(is_evidence(answer.text, item["expect"]))

    def mean(values) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    return {
        "chunks": len(index.chunks),
        "avg_chars": round(sum(len(c.text) for c in index.chunks) / len(index.chunks), 1),
        "evidence_recall": mean(hits),
        "evidence_mrr": mean(rrs),
        "answer_match": mean(matches),
        "refusal_acc": mean(refusals),
    }


def ablate(
    docs: str,
    dataset: str,
    sizes=SIZES,
    retrievers=RETRIEVERS,
    k: int = 4,
    backend: str | None = None,
    packing=(False,),
) -> list[tuple[str, int, dict]]:
    data = load_dataset(dataset)
    return [
        (
            f"{retriever} + pack" if pack else retriever,
            size,
            evaluate_size(docs, data, size, retriever, k, backend, pack),
        )
        for retriever in retrievers
        for pack in packing
        for size in sizes
    ]


def to_markdown(results: list[tuple[str, int, dict]]) -> str:
    lines = [
        "| retriever | max_chars | " + " | ".join(COLUMNS) + " |",
        "|---" * (len(COLUMNS) + 2) + "|",
    ]
    for retriever, size, metrics in results:
        cells = [str(metrics[c]) if c in ("chunks", "avg_chars") else f"{metrics[c]:.3f}" for c in COLUMNS]
        lines.append(f"| {retriever} | {size} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docs", default="data/docs")
    parser.add_argument("--dataset", default="evals/dataset.jsonl")
    parser.add_argument("--backend", choices=["extractive", "claude"])
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--retriever", action="append", choices=["bm25", "dense", "hybrid"])
    parser.add_argument(
        "--pack", action="store_true", help="also run with consecutive sections packed up to max_chars"
    )
    parser.add_argument("--out", help="write the Markdown table to this file")
    args = parser.parse_args(argv)

    packing = (False, True) if args.pack else (False,)
    results = ablate(
        args.docs, args.dataset, args.sizes, args.retriever or RETRIEVERS, args.k, args.backend, packing
    )
    table = to_markdown(results)
    print(table, end="")
    if args.out:
        Path(args.out).write_text(table, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

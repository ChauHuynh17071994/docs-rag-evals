"""Command line interface: ``rag ingest|ask|chat|explain|feedback|eval``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from .conversation import get_condenser
from .index import RETRIEVERS, Index
from .llm import get_llm
from .pipeline import RagPipeline
from .rerank import LexicalReranker
from .rewrite import get_rewriter
from .safety import InjectionScanner


def _pipeline(args: argparse.Namespace) -> RagPipeline:
    opts = {"retriever": args.retriever}
    index = Index.load(args.index, **opts) if args.index else Index.from_folder(args.docs, **opts)
    return RagPipeline(
        index,
        get_llm(args.backend),
        k=args.k,
        min_score=args.min_score,
        min_similarity=args.min_similarity,
        reranker=LexicalReranker() if args.rerank else None,
        rewriter=get_rewriter(args.rewrite),
        min_coverage=args.min_coverage,
        condenser=get_condenser(args.condense),
        guard=InjectionScanner() if args.guard else None,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__)
    parser.add_argument("--docs", default="data/docs", help="folder of documents (.md, .txt, .html)")
    parser.add_argument("--index", help="prebuilt index.json (skips chunking)")
    parser.add_argument("--backend", choices=["extractive", "claude"], help="LLM backend")
    parser.add_argument("-k", type=int, default=4, help="chunks to retrieve")
    parser.add_argument(
        "--retriever",
        choices=RETRIEVERS,
        default=os.environ.get("RAG_RETRIEVER", "bm25"),
        help="bm25 (lexical), dense (hashing embeddings) or hybrid (reciprocal rank fusion)",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        default=os.environ.get("RAG_RERANK", "") == "1",
        help="rerank a 20-chunk candidate pool before keeping the top k",
    )
    parser.add_argument(
        "--rewrite",
        choices=["none", "glossary", "claude"],
        default=os.environ.get("RAG_REWRITE", "none"),
        help="rewrite short queries (<= 3 terms) before retrieval",
    )
    parser.add_argument("--min-score", type=float, default=1.5, help="BM25 refusal threshold")
    parser.add_argument("--min-similarity", type=float, default=0.22, help="dense cosine refusal threshold")
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=float(os.environ.get("RAG_MIN_COVERAGE", "0")),
        help="refuse when less than this share of query terms appears in the retrieved chunks",
    )
    parser.add_argument(
        "--condense",
        choices=["none", "rules", "claude"],
        default=os.environ.get("RAG_CONDENSER", "rules"),
        help="rewrite follow-up questions into standalone ones using the conversation history",
    )
    parser.add_argument(
        "--guard",
        action="store_true",
        default=os.environ.get("RAG_GUARD", "") == "1",
        help="drop retrieved chunks that look like prompt injections before generation",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="chunk documents and write index.json")
    ingest.add_argument("--out", default="index.json")
    ingest.add_argument(
        "--update", action="store_true", help="reuse chunks of unchanged documents from an existing --out"
    )
    ingest.add_argument("--max-chars", type=int, default=800, help="maximum chunk length")
    ingest.add_argument(
        "--pack", action="store_true", help="merge consecutive short sections up to --max-chars"
    )

    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print the full answer object")
    ask.add_argument(
        "--source", action="append", help="only search this document (repeatable), e.g. travel-policy.md"
    )

    ask.add_argument("--history", action="append", help="an earlier question (repeatable, oldest first)")

    chat = sub.add_parser("chat", help="answer questions from stdin, one per line, as one conversation")
    chat.add_argument("--json", action="store_true", help="print one answer object per line")

    fb = sub.add_parser("feedback", help="summarise ratings collected by POST /feedback")
    fb.add_argument("--path", default=os.environ.get("RAG_FEEDBACK_PATH", "feedback.jsonl"))
    fb.add_argument("--top", type=int, default=5, help="how many downvoted questions to list")
    fb.add_argument("--json", action="store_true", help="print the summary as JSON")
    fb.add_argument(
        "--export",
        metavar="PATH",
        help="write downvoted questions as eval rows to review (JSON lines; '-' for stdout)",
    )
    fb.add_argument(
        "--dataset",
        default="evals/dataset.jsonl",
        help="skip questions already in this eval set when exporting",
    )

    explain = sub.add_parser("explain", help="show which query terms drive the top retrieved chunks")
    explain.add_argument("question")

    ev = sub.add_parser("eval", help="run the evaluation suite")
    ev.add_argument("--dataset", default="evals/dataset.jsonl")
    ev.add_argument("--report", default="eval_report.json")
    ev.add_argument("--gate", action="store_true", help="exit 1 if metrics fall below thresholds")
    ev.add_argument("--markdown", help="also write a per-question Markdown report to this path")
    ev.add_argument(
        "--judge",
        choices=["none", "lexical", "claude"],
        default="none",
        help="score faithfulness of answers to their cited chunks",
    )

    args = parser.parse_args(argv)

    if args.command == "ingest":
        if args.update and os.path.exists(args.out):
            index, report = Index.update_from_folder(
                Index.load(args.out), args.docs, max_chars=args.max_chars, pack=args.pack
            )
            print(f"Documents: {report.summary()}")
        else:
            index = Index.from_folder(args.docs, max_chars=args.max_chars, pack=args.pack)
        index.save(args.out)
        print(f"Indexed {len(index.chunks)} chunks -> {args.out}")
        return 0

    if args.command == "ask":
        try:
            answer = _pipeline(args).ask(args.question, sources=args.source, history=args.history)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(asdict(answer), indent=2) if args.json else answer.text)
        return 0

    if args.command == "chat":
        pipeline = _pipeline(args)
        history: list[str] = []
        for line in sys.stdin:
            question = line.strip()
            if not question:
                continue
            answer = pipeline.ask(question, history=history)
            if args.json:
                print(json.dumps(asdict(answer)))
            else:
                condensed = answer.meta.get("condensed_question")
                print(f"> {question}" + (f"\n  (as: {condensed})" if condensed else ""))
                print(answer.text)
            history.append(question)
        return 0

    if args.command == "feedback":
        from .feedback import export_candidates, load, summarise

        if args.export:
            known = []
            if Path(args.dataset).exists():
                lines = Path(args.dataset).read_text(encoding="utf-8").splitlines()
                known = [json.loads(line)["question"] for line in lines if line.strip()]
            rows = export_candidates(load(args.path), known)
            text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            if args.export == "-":
                sys.stdout.write(text)
            else:
                Path(args.export).write_text(text, encoding="utf-8")
                print(f"wrote {len(rows)} candidate eval rows to {args.export}", file=sys.stderr)
            return 0

        summary = summarise(load(args.path), top=args.top)
        if args.json:
            print(json.dumps(summary, indent=2))
            return 0
        if not summary["n"]:
            print(f"no feedback in {args.path}")
            return 0

        def pct(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.1%}"

        print(f"ratings: {summary['n']} ({summary['up']} up, {summary['down']} down)")
        overall, answered = pct(summary["helpful_rate"]), pct(summary["helpful_rate_answered"])
        refused = pct(summary["helpful_rate_refused"])
        print(f"helpful: {overall} overall, {answered} answered, {refused} refused")
        if summary["most_downvoted"]:
            print("most downvoted:")
            for row in summary["most_downvoted"]:
                print(f"  {row['down']:>3}  {row['question']}")
        for comment in summary["comments"]:
            print(f"  comment: {comment}")
        return 0

    if args.command == "explain":
        pipeline = _pipeline(args)
        query = pipeline.rewriter.rewrite(args.question) if pipeline.rewriter else args.question
        if query != args.question:
            print(f"rewritten: {query}")
        for hit in pipeline.retrieve(query):
            print(f"{hit.chunk.id}  bm25={hit.score:.3f}  dense={hit.dense:.3f}")
            for term, idf, freq, contribution in pipeline.index.explain(query, hit.chunk.id):
                print(f"    {term:<16} idf={idf:5.2f} tf={freq:<3} +{contribution:.3f}")
        return 0

    from evals.run_eval import run  # local import: evals is a dev-time package

    return run(
        _pipeline(args), args.dataset, args.report, gate=args.gate, markdown=args.markdown, judge=args.judge
    )


if __name__ == "__main__":
    sys.exit(main())

"""Answer pipeline: retrieve -> refuse if weak evidence -> generate -> validate citations."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field

from .bm25 import stems
from .conversation import Condenser
from .index import Hit, Index
from .llm import LLM, REFUSAL, Usage, generate
from .rerank import Reranker
from .rewrite import Rewriter
from .safety import InjectionScanner


def _ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


CITATION = re.compile(r"\[([^\[\]]+?\.(?:md|txt|html?)#\d+)\]")


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    citations: list[str]
    invalid_citations: list[str]
    retrieved: list[str]
    top_score: float
    latency_ms: float
    backend: str
    meta: dict = field(default_factory=dict)

    @property
    def grounded(self) -> bool:
        """Answered, cited at least one chunk, and cited nothing outside the retrieved context."""
        return not self.refused and bool(self.citations) and not self.invalid_citations


@dataclass
class Prepared:
    """Everything decided before generation: the context, or a refusal that needs no LLM call."""

    question: str
    generation_question: str
    hits: list[Hit]
    retrieved: list[str]
    top: float
    start: float
    meta: dict
    refusal: Answer | None = None

    @property
    def context(self):
        return [h.chunk for h in self.hits]


class RagPipeline:
    def __init__(
        self,
        index: Index,
        llm: LLM,
        k: int = 4,
        min_score: float = 1.5,
        min_similarity: float = 0.22,
        reranker: Reranker | None = None,
        candidates: int = 20,
        rewriter: Rewriter | None = None,
        min_coverage: float = 0.0,
        condenser: Condenser | None = None,
        guard: InjectionScanner | None = None,
    ) -> None:
        self.index = index
        self.llm = llm
        self.k = k
        self.min_score = min_score
        self.min_similarity = min_similarity
        self.reranker = reranker
        self.candidates = candidates
        self.rewriter = rewriter
        self.min_coverage = min_coverage
        self.condenser = condenser
        self.guard = guard

    def fingerprint(self) -> str:
        """Hash of everything besides the question that changes an answer (for caching)."""
        config = {
            "llm": self.llm.name,
            "k": self.k,
            "min_score": self.min_score,
            "min_similarity": self.min_similarity,
            "min_coverage": self.min_coverage,
            "retriever": self.index.retriever,
            "reranker": self.reranker.name if self.reranker else None,
            "candidates": self.candidates,
            "rewriter": self.rewriter.name if self.rewriter else None,
            "condenser": self.condenser.name if self.condenser else None,
            "guard": self.guard is not None,
            "documents": self.index.hashes,
            "chunks": len(self.index.chunks),
        }
        return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def retrieve(self, question: str, sources: list[str] | None = None) -> list[Hit]:
        """Retrieve for ``question`` (already rewritten, if a rewriter is configured)."""
        if self.reranker is None:
            return self.index.search(question, self.k, sources=sources)
        pool = self.index.search(question, max(self.k, self.candidates), sources=sources)
        return self.reranker.rerank(question, pool)[: self.k]

    @staticmethod
    def coverage(query: str, hits: list[Hit]) -> float:
        """Share of the query's content terms that occur anywhere in the retrieved chunks.

        A high BM25 score can come from one rare term (the company name) while the rest of
        the question ("pension provider") appears nowhere; low coverage flags that case.
        """
        terms = stems(query)
        if not terms:
            return 0.0
        seen = {t for h in hits for t in stems(f"{h.chunk.title} {h.chunk.text}")}
        return sum(t in seen for t in terms) / len(terms)

    def ask(
        self, question: str, sources: list[str] | None = None, history: list[str] | None = None
    ) -> Answer:
        """Answer ``question``.

        Runs :meth:`prepare`, calls the LLM when there is evidence, then :meth:`finish`.
        """
        prepared = self.prepare(question, sources=sources, history=history)
        if prepared.refusal is not None:
            return prepared.refusal
        t = time.perf_counter()
        text, usage = generate(self.llm, prepared.generation_question, prepared.context)
        return self.finish(prepared, text, usage, _ms_since(t))

    def prepare(
        self, question: str, sources: list[str] | None = None, history: list[str] | None = None
    ) -> Prepared:
        """Condense, rewrite, retrieve, guard and check the evidence for ``question``.

        ``sources`` limits retrieval to those document names. ``history`` holds the earlier
        user questions of a conversation, oldest first; with a condenser configured, a
        follow-up is rewritten into a standalone query for retrieval (and for generation
        when the condenser produces a full question). Without a condenser the history is ignored.
        """
        start = time.perf_counter()
        timings: dict[str, float] = {}
        standalone = generation_question = question
        if history and self.condenser is not None:
            standalone = self.condenser.condense(question, history)
            if self.condenser.for_generation:
                generation_question = standalone
            timings["condense_ms"] = _ms_since(start)
        t = time.perf_counter()
        query = self.rewriter.rewrite(standalone) if self.rewriter else standalone
        timings["rewrite_ms"] = _ms_since(t)
        t = time.perf_counter()
        hits = self.retrieve(query, sources)
        timings["retrieve_ms"] = _ms_since(t)
        flagged: dict[str, list[str]] = {}
        if self.guard is not None:
            # Drop chunks that address the model before they can reach the prompt. The
            # thresholds below then see only the clean evidence, so a question whose only
            # evidence was poisoned is refused.
            t = time.perf_counter()
            flagged = {
                cid: sorted({f.rule for f in findings})
                for cid, findings in self.guard.flagged([h.chunk for h in hits]).items()
            }
            hits = [h for h in hits if h.chunk.id not in flagged]
            timings["guard_ms"] = _ms_since(t)
        top = max((h.score for h in hits), default=0.0)
        top_dense = max((h.dense for h in hits), default=0.0)
        retrieved = [h.chunk.id for h in hits]
        coverage = self.coverage(query, hits)
        meta = {
            "retriever": self.index.retriever,
            "reranker": self.reranker.name if self.reranker else None,
            "top_dense": round(top_dense, 3),
            "coverage": round(coverage, 3),
            "timings": timings,
            "usage": asdict(Usage()),
        }
        if standalone != question:
            meta["condensed_question"] = standalone
        if query != standalone:
            meta["rewritten_query"] = query
        if sources:
            meta["sources"] = sorted(sources)
        if self.guard is not None:
            meta["flagged_chunks"] = flagged

        prepared = Prepared(question, generation_question, hits, retrieved, top, start, meta)
        # Weak evidence from every retriever: refuse without spending an LLM call.
        if top < self.min_score and top_dense < self.min_similarity:
            meta["refusal_reason"] = "weak_evidence"
            prepared.refusal = self._result(question, REFUSAL, [], retrieved, top, start, meta)
        # Strong score but most of the question is absent from the evidence: refuse too.
        elif coverage < self.min_coverage:
            meta["refusal_reason"] = "low_coverage"
            prepared.refusal = self._result(question, REFUSAL, [], retrieved, top, start, meta)
        return prepared

    def finish(self, prepared: Prepared, text: str, usage: Usage, generate_ms: float) -> Answer:
        """Validate the citations of a generated ``text`` and build the answer."""
        meta = prepared.meta
        meta["timings"]["generate_ms"] = generate_ms
        meta["usage"] = asdict(usage)
        if text.strip() == REFUSAL:
            meta["refusal_reason"] = "model"
        p = prepared
        return self._result(p.question, text, p.retrieved, p.retrieved, p.top, p.start, meta)

    def _result(self, question, text, allowed, retrieved, top, start, meta) -> Answer:
        cited = list(dict.fromkeys(CITATION.findall(text)))
        allowed_set = set(allowed)
        return Answer(
            question=question,
            text=text,
            refused=text.strip() == REFUSAL,
            citations=[c for c in cited if c in allowed_set],
            invalid_citations=[c for c in cited if c not in allowed_set],
            retrieved=retrieved,
            top_score=round(top, 3),
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            backend=self.llm.name,
            meta=meta,
        )

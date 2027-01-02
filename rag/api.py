"""HTTP API. Run with: ``uvicorn rag.api:app --reload``."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .cache import AnswerCache, cache_key
from .conversation import get_condenser
from .feedback import FeedbackStore, RecentAnswers
from .index import Index
from .llm import get_llm
from .llm import stream as stream_answer
from .observability import configure_logging, request_context
from .pipeline import RagPipeline
from .prometheus import Histogram, metric
from .ratelimit import get_limiter, rate_limit
from .rerank import LexicalReranker
from .rewrite import get_rewriter
from .safety import InjectionScanner
from .security import get_api_keys, require_api_key

log = configure_logging().getChild("api")
app = FastAPI(title="docs-rag-evals", version=__version__)
LATENCY = Histogram()


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Assign a request id (or reuse X-Request-ID), log one JSON line per request."""
    with request_context(request.headers.get("x-request-id")) as rid:
        start = time.perf_counter()
        request.state.request_id = rid
        try:
            response = await call_next(request)
        except Exception:
            log.exception("request failed", extra={"method": request.method, "path": request.url.path})
            raise
        response.headers["X-Request-ID"] = rid
        LATENCY.observe(time.perf_counter() - start, request.url.path)
        log.info(
            "request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - start) * 1000, 2),
            },
        )
        return response


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    sources: list[str] | None = Field(
        default=None, description="only search these documents, e.g. ['travel-policy.md']"
    )
    history: list[str] | None = Field(
        default=None,
        max_length=20,
        description="earlier user questions of the conversation, oldest first",
    )


class AskResponse(BaseModel):
    answer: str
    refused: bool
    grounded: bool
    citations: list[str]
    invalid_citations: list[str]
    retrieved: list[str]
    top_score: float
    latency_ms: float
    backend: str
    request_id: str | None = None
    coverage: float | None = None
    refusal_reason: str | None = None
    condensed_question: str | None = None
    flagged_chunks: dict[str, list[str]] | None = None
    timings: dict[str, float] = Field(default_factory=dict)
    usage: dict[str, int | float] = Field(default_factory=dict)
    cached: bool = False


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    """Build the pipeline from environment variables (same names as the CLI flags).

    ``RAG_INDEX`` points at a prebuilt ``index.json`` (as written by ``rag ingest``); when it
    is unset the documents in ``RAG_DOCS`` are chunked at startup.
    """
    retriever = os.environ.get("RAG_RETRIEVER", "bm25")
    index_path = os.environ.get("RAG_INDEX")
    if index_path:
        index = Index.load(index_path, retriever=retriever)
    else:
        index = Index.from_folder(os.environ.get("RAG_DOCS", "data/docs"), retriever=retriever)
    reranker = LexicalReranker() if os.environ.get("RAG_RERANK") == "1" else None
    rewriter = get_rewriter(os.environ.get("RAG_REWRITE", "none"))
    min_coverage = float(os.environ.get("RAG_MIN_COVERAGE", "0"))
    condenser = get_condenser(os.environ.get("RAG_CONDENSER", "rules"))
    return RagPipeline(
        index,
        get_llm(),
        reranker=reranker,
        rewriter=rewriter,
        min_coverage=min_coverage,
        condenser=condenser,
        guard=InjectionScanner() if os.environ.get("RAG_GUARD") == "1" else None,
    )


@lru_cache(maxsize=1)
def get_cache() -> AnswerCache | None:
    """Answer cache sized by ``RAG_CACHE_SIZE`` (0 or unset: off), entries live ``RAG_CACHE_TTL`` s."""
    size = int(os.environ.get("RAG_CACHE_SIZE", "0"))
    if size <= 0:
        return None
    return AnswerCache(max_size=size, ttl_s=float(os.environ.get("RAG_CACHE_TTL", "3600")))


COUNTERS = {"answers": 0, "refusals": 0, "grounded": 0, "feedback_up": 0, "feedback_down": 0}
RECENT = RecentAnswers()


@lru_cache(maxsize=1)
def get_feedback_store() -> FeedbackStore:
    return FeedbackStore(os.environ.get("RAG_FEEDBACK_PATH", "feedback.jsonl"))


class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=100, description="X-Request-ID of the /ask call")
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=1000)
STARTED = time.time()
# Auth runs first so the rate limit is counted per API key.
PROTECTED = [Depends(require_api_key), Depends(rate_limit)]

STATIC = Path(__file__).parent / "static"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def ui() -> str:
    """Single-page UI: a question box that renders the answer, its citations and timings."""
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/chunks/{chunk_id}")
def chunk(chunk_id: str) -> dict:
    """Return a chunk by id so citations can be inspected."""
    found = get_pipeline().index.get(chunk_id)
    if found is None:
        raise HTTPException(status_code=404, detail=f"unknown chunk: {chunk_id}")
    return asdict(found)


@app.get("/health")
def health() -> dict:
    pipeline = get_pipeline()
    return {
        "status": "ok",
        "chunks": len(pipeline.index.chunks),
        "sources": pipeline.index.sources,
        "backend": pipeline.llm.name,
        "retriever": pipeline.index.retriever,
        "reranker": pipeline.reranker.name if pipeline.reranker else None,
        "rewriter": pipeline.rewriter.name if pipeline.rewriter else None,
        "min_coverage": pipeline.min_coverage,
        "condenser": pipeline.condenser.name if pipeline.condenser else None,
        "guard": pipeline.guard is not None,
        "cache_size": cache.max_size if (cache := get_cache()) is not None else 0,
        "auth": bool(get_api_keys()),
    }


@app.get("/metrics", response_model=None)
def metrics(format: Literal["json", "prometheus"] = "json") -> dict | PlainTextResponse:
    """Answer counters since startup and the answer cache state, as JSON or Prometheus text."""
    cache = get_cache()
    limiter = get_limiter()
    if format == "prometheus":
        return PlainTextResponse(prometheus_text(cache, limiter), media_type=PROMETHEUS_TYPE)
    return {
        "uptime_s": round(time.time() - STARTED, 1),
        **COUNTERS,
        "cache": cache.snapshot() if cache is not None else None,
        "rate_limited": limiter.rejected if limiter is not None else 0,
    }


PROMETHEUS_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def prometheus_text(cache: AnswerCache | None, limiter) -> str:
    lines = metric("rag_uptime_seconds", "gauge", "Seconds since the process started.", time.time() - STARTED)
    lines += metric("rag_answers_total", "counter", "Answers returned by /ask.", COUNTERS["answers"])
    lines += metric("rag_refusals_total", "counter", "Refused answers.", COUNTERS["refusals"])
    lines += metric("rag_grounded_total", "counter", "Grounded answers.", COUNTERS["grounded"])
    lines += [
        "# HELP rag_feedback_total Ratings received by /feedback.",
        "# TYPE rag_feedback_total counter",
        f'rag_feedback_total{{rating="up"}} {COUNTERS["feedback_up"]}',
        f'rag_feedback_total{{rating="down"}} {COUNTERS["feedback_down"]}',
    ]
    if cache is not None:
        stats = cache.snapshot()
        lines += metric("rag_cache_hits_total", "counter", "Answer cache hits.", stats["hits"])
        lines += metric("rag_cache_misses_total", "counter", "Answer cache misses.", stats["misses"])
        lines += metric("rag_cache_entries", "gauge", "Entries in the answer cache.", stats["size"])
    rejected = limiter.rejected if limiter is not None else 0
    lines += metric("rag_rate_limited_total", "counter", "Requests rejected with 429.", rejected)
    lines += LATENCY.render(
        "rag_request_duration_seconds", "HTTP request latency by path.", "path"
    )
    return "\n".join(lines) + "\n"


@app.post("/ask", response_model=AskResponse, dependencies=PROTECTED)
def ask(body: AskRequest, request: Request) -> AskResponse:
    start = time.perf_counter()
    pipeline = get_pipeline()
    cache = get_cache()
    key = result = None
    if cache is not None:
        key = cache_key(body.question, body.history, body.sources, pipeline.fingerprint())
        result = cache.get(key)
    cached = result is not None
    if result is None:
        try:
            result = pipeline.ask(body.question, sources=body.sources, history=body.history)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if cache is not None:
            cache.put(key, result)
    return build_response(result, body, request, cached, start)


def build_response(result, body: AskRequest, request: Request, cached: bool, start: float) -> AskResponse:
    """Turn a pipeline answer into the API body, count it, remember it for feedback, log it."""
    COUNTERS["answers"] += 1
    COUNTERS["refusals"] += result.refused
    COUNTERS["grounded"] += result.grounded
    data = asdict(result)
    data["answer"] = data.pop("text")
    meta = data.pop("meta")
    data.pop("question")
    timings, usage = meta.get("timings", {}), meta.get("usage", {})
    if cached:
        # Report what this request cost, not what the original one did.
        data["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        timings = {"cache_ms": data["latency_ms"]}
        usage = {**usage, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    response = AskResponse(
        grounded=result.grounded,
        request_id=getattr(request.state, "request_id", None),
        timings=timings,
        usage=usage,
        cached=cached,
        coverage=meta.get("coverage"),
        refusal_reason=meta.get("refusal_reason"),
        condensed_question=meta.get("condensed_question"),
        flagged_chunks=meta.get("flagged_chunks"),
        **data,
    )
    if response.request_id:
        RECENT.add(
            response.request_id,
            {
                "question": body.question,
                "answer": response.answer,
                "refused": response.refused,
                "citations": response.citations,
                "backend": response.backend,
            },
        )
    log.info(
        "answer",
        extra={
            "backend": result.backend,
            "refused": result.refused,
            "grounded": result.grounded,
            "citations": len(result.citations),
            "invalid_citations": len(result.invalid_citations),
            "top_score": result.top_score,
            "latency_ms": response.latency_ms,
            "cached": cached,
            "streamed": getattr(request.state, "streamed", False),
            **response.timings,
            **response.usage,
        },
    )
    return response


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/ask/stream", dependencies=PROTECTED)
def ask_stream(body: AskRequest, request: Request) -> StreamingResponse:
    """Server-sent events: ``context``, then ``delta`` pieces of the answer, then ``done``.

    ``done`` carries the same body as ``/ask``, with citations validated on the full text.
    Errors in the request (an unknown source) are returned as HTTP 400 before streaming starts.
    """
    start = time.perf_counter()
    request.state.streamed = True
    pipeline = get_pipeline()
    cache = get_cache()
    key = cached_result = prepared = None
    if cache is not None:
        key = cache_key(body.question, body.history, body.sources, pipeline.fingerprint())
        cached_result = cache.get(key)
    if cached_result is None:
        try:
            prepared = pipeline.prepare(body.question, sources=body.sources, history=body.history)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def events() -> Iterator[str]:
        if cached_result is not None:
            yield sse("context", {"retrieved": cached_result.retrieved, "cached": True})
            yield sse("delta", {"text": cached_result.text})
            yield sse("done", build_response(cached_result, body, request, True, start).model_dump())
            return
        meta = prepared.meta
        yield sse(
            "context",
            {
                "retrieved": prepared.retrieved,
                "condensed_question": meta.get("condensed_question"),
                "flagged_chunks": meta.get("flagged_chunks"),
                "cached": False,
            },
        )
        if prepared.refusal is not None:
            result = prepared.refusal
            yield sse("delta", {"text": result.text})
        else:
            t = time.perf_counter()
            text_stream = stream_answer(pipeline.llm, prepared.generation_question, prepared.context)
            for piece in text_stream:
                yield sse("delta", {"text": piece})
            result = pipeline.finish(prepared, text_stream.text, text_stream.usage, _ms(t))
        if cache is not None:
            cache.put(key, result)
        yield sse("done", build_response(result, body, request, False, start).model_dump())

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


@app.post("/feedback", dependencies=PROTECTED)
def feedback(body: FeedbackRequest) -> dict:
    """Record a rating for an answer this server gave, identified by its request id."""
    shown = RECENT.get(body.request_id)
    if shown is None:
        raise HTTPException(status_code=404, detail=f"no recent answer with request id {body.request_id}")
    entry = get_feedback_store().append(
        {"request_id": body.request_id, "rating": body.rating, "comment": body.comment, **shown}
    )
    COUNTERS[f"feedback_{body.rating}"] += 1
    log.info("feedback", extra={"rating": body.rating, "refused": shown["refused"]})
    return {"status": "recorded", "ts": entry["ts"]}

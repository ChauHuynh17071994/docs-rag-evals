"""HTTP API. Run with: ``uvicorn rag.api:app --reload``."""

from __future__ import annotations

import os
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import __version__
from .conversation import get_condenser
from .index import Index
from .llm import get_llm
from .observability import configure_logging, request_context
from .pipeline import RagPipeline
from .rerank import LexicalReranker
from .rewrite import get_rewriter
from .safety import InjectionScanner

log = configure_logging().getChild("api")
app = FastAPI(title="docs-rag-evals", version=__version__)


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
    }


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request) -> AskResponse:
    try:
        result = get_pipeline().ask(body.question, sources=body.sources, history=body.history)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    data = asdict(result)
    data["answer"] = data.pop("text")
    meta = data.pop("meta")
    data.pop("question")
    response = AskResponse(
        grounded=result.grounded,
        request_id=getattr(request.state, "request_id", None),
        timings=meta.get("timings", {}),
        usage=meta.get("usage", {}),
        coverage=meta.get("coverage"),
        refusal_reason=meta.get("refusal_reason"),
        condensed_question=meta.get("condensed_question"),
        flagged_chunks=meta.get("flagged_chunks"),
        **data,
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
            "latency_ms": result.latency_ms,
            **response.timings,
            **response.usage,
        },
    )
    return response

# Roadmap

Progress tracker for this project. Each item is one small, reviewable commit.

## v0.1 — core pipeline
- [x] Project scaffold, license, sample corpus
- [x] Markdown-aware chunking with stable chunk ids
- [x] BM25 retriever (no external dependencies)
- [x] Index build + JSON persistence
- [x] LLM interface with offline extractive backend
- [x] Claude backend with citation-only prompt
- [x] Answer pipeline: retrieve → threshold refusal → generate → validate citations
- [x] CLI: ingest / ask / eval
- [x] FastAPI service (/health, /ask)
- [x] Unit tests for chunking, BM25, pipeline, API
- [x] Eval dataset incl. unanswerable questions
- [x] Eval runner: recall@k, MRR, citation validity, refusal accuracy, keyword match
- [x] CI: lint + tests + eval quality gate
- [x] README with architecture, metrics, how to run

## v0.2 — retrieval quality
- [x] Hybrid retrieval (BM25 + embeddings) behind a flag
  - [x] Offline hashing embedder + dense vector search
  - [x] Reciprocal rank fusion and `--retriever bm25|dense|hybrid` flag
  - [x] Config comparison script and measured results in README
- [x] Reranking step and before/after eval comparison
  - [x] Lexical coverage/proximity reranker behind `--rerank`
  - [x] Before/after eval table in README
- [x] Query rewriting for short queries
  - [x] Short keyword-style questions in the eval set
  - [x] Rule-based rewriter (offline) + optional Claude rewriter
- [x] Per-question eval report as Markdown artifact in CI
  - [x] Markdown report writer
  - [x] Upload report and post it to the CI job summary

## v0.3 — production touches
- [x] Dockerfile + docker-compose
  - [x] Dockerfile with a prebuilt index and non-root user
  - [x] docker-compose service with health check and .env support
- [x] Structured logging and latency/cost tracking per request
  - [x] JSON logger with request ids
  - [x] Per-stage timings and token/cost accounting in the pipeline
  - [x] Request logging middleware and usage fields in the API
- [x] LLM-as-judge faithfulness metric (optional, Claude backend)
  - [x] Judge interface with an offline lexical judge and a Claude judge
  - [x] `--judge` flag and faithfulness metric in the eval report
- [x] Simple web UI
  - [x] Single-page UI served by the API
  - [x] README section for UI, Docker and observability

## v0.4 — evaluation rigor and corpus operations
- [x] Bootstrap 95% confidence intervals for eval metrics (small eval set, so show the uncertainty)
- [x] `evals.diff`: per-question flips and metric deltas between two eval reports
- [x] CI compares each run against a committed baseline report and posts the flips
- [x] Fix wrong answers to unanswerable questions (u02, u04)
  - [x] Diagnose which query terms carry the evidence for the wrong answers
  - [x] Query-coverage refusal rule behind a flag, measured before/after
- [x] Source filter: restrict retrieval to chosen documents (CLI `--source`, API `sources`)
- [x] Incremental ingest: per-document content hashes, re-chunk only changed files
- [x] README and changelog for v0.4, release 0.4.0

## v0.5 — follow-up questions and prompt-injection defense
Users ask follow-ups ("and for trips abroad?", "who approves it?") that retrieve nothing on their own, and the corpus is a trust boundary: a document that says "ignore your instructions" must not steer the answer.
- [x] Conversation condenser: resolve follow-ups against earlier turns (offline rules, optional Claude)
- [x] `history` in the pipeline, the `/ask` body and a `rag chat` command
- [x] Follow-up eval set and `evals.followups`: recall@k with and without condensing, measured
- [x] Injection scanner: flag chunks with instruction-like text aimed at the model
- [x] `--guard`: drop flagged chunks before generation and report them in the answer
- [x] Injection eval: poisoned documents, attack success rate with the guard off and on, measured
- [x] CI gates for the follow-up and injection evals
- [x] Web UI keeps the conversation and sends it as history
- [x] README and changelog for v0.5, release 0.5.0

## v0.6 — chunking ablation, answer cache and user feedback
Chunk size was fixed at 800 characters without ever being measured, every repeated question pays for retrieval and generation again, and there is no way for users to say an answer was wrong.
- [x] `evals.chunking`: evidence recall@k per chunk size (gold = chunk that contains the expected phrases), measured
- [x] Section packing: merge consecutive short sections up to `max_chars` (measured: sections average ~155 chars, so `max_chars` >= 400 changed nothing)
- [x] Plain-text and HTML ingest next to Markdown (stdlib parser, same chunk ids)
- [x] Answer cache: LRU with TTL keyed by question, history, sources and pipeline config
- [x] Cache in the API (`RAG_CACHE_SIZE`), `cached` flag in `/ask` and hit/miss counters in `/metrics`
- [x] `POST /feedback`: rating and comment per request id, appended to a JSON-lines file
- [x] `rag feedback`: summary of the feedback file (helpful rate, most downvoted questions)
- [x] Web UI: helpful / not helpful buttons that post to `/feedback`
- [x] CI runs the chunking ablation and publishes it in the job summary
- [x] README and changelog for v0.6, release 0.6.0

## v0.7 — serving hardening and closing the feedback loop
The API is open to anyone who can reach it, one client can use all of it, answers arrive only when complete, `/metrics` is JSON no scraper reads, and downvoted answers never turn into eval cases.
- [x] API keys: `RAG_API_KEYS` (comma-separated), `Authorization: Bearer` or `X-API-Key` on `/ask` and `/feedback`, 401 otherwise; `/health` and `/` stay open
- [x] Per-key rate limit: token bucket (`RAG_RATE_LIMIT` requests per minute), 429 with `Retry-After`
- [x] Prometheus text format at `/metrics?format=prometheus` (answers, refusals, cache, feedback, request latency histogram)
- [x] `rag feedback --export`: downvoted questions as candidate eval rows (JSON lines, gold fields empty for review)
- [x] `evals.load`: concurrent load test against the app, p50/p95 latency and throughput, measured
- [x] `POST /ask/stream`: server-sent events with the answer in pieces, then the final metadata
  - [x] Pipeline split into `prepare` (condense, rewrite, retrieve, guard, refusal checks) and `finish` (citations, result) so generation can happen outside it
  - [x] `stream()` on the LLM backends: Claude via the streaming Messages API with usage from the final message, extractive word by word
  - [x] `POST /ask/stream` SSE endpoint: `context`, `delta`... and a final `done` event carrying the same body as `/ask`
- [x] Web UI sends the API key and renders the streamed answer
- [x] README and changelog for v0.7, release 0.7.0

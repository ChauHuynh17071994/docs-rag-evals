# Changelog

## 0.7.0 — serving hardening and closing the feedback loop

- `POST /ask/stream`: server-sent events (`context`, `delta`..., `done` with the `/ask` body). Claude streams through the streaming Messages API with usage from the final message; the offline backend streams word by word. Uses and fills the answer cache; unknown sources still return HTTP 400 before streaming.
- `RagPipeline.prepare` / `finish`: the pipeline split around generation, same results as `ask` (no per-question change against the baseline).
- Optional API keys (`RAG_API_KEYS`, `Authorization: Bearer` or `X-API-Key`) on `/ask`, `/ask/stream` and `/feedback`; `/health` reports `auth`.
- Per-key token-bucket rate limit (`RAG_RATE_LIMIT`, `RAG_RATE_BURST`): HTTP 429 with `Retry-After`, rejections in `/metrics`.
- `/metrics?format=prometheus`: answer, refusal, feedback, cache and rate-limit counters and a request latency histogram by path.
- `rag feedback --export`: downvoted questions as eval rows with empty gold labels and what the user saw under `review`.
- `evals.load`: in-process load test. Measured offline on 2 vCPUs: ~450 req/s from concurrency 8, p95 3.5 ms at concurrency 1 and 23 ms at 8. CI publishes a 300-request run.
- Web UI streams the answer and asks for an API key when the server requires one.

## 0.6.0 — chunking ablation, answer cache and user feedback

- `evals.chunking`: evidence recall@k, MRR, answer match and refusal accuracy per chunk size (100/200/400/800) for bm25 and hybrid, with size-independent evidence labels. Measured: recall does not change with size (hybrid 0.966), MRR rises with longer chunks (0.851 → 0.925), answer match falls (0.862 → 0.759). CI publishes the table in the job summary.
- Section packing (`--pack`, `chunk_markdown(pack=True)`): merges consecutive short sections up to `max_chars`; 6 chunks instead of 20 at 800 characters, best MRR (hybrid 0.948).
- Plain-text (`.txt`) and HTML ingest next to Markdown, with the same chunk id scheme.
- Answer cache: LRU with TTL keyed by question, history, sources and pipeline fingerprint (`RAG_CACHE_SIZE`, `RAG_CACHE_TTL`); `cached` flag and `cache_ms` in `/ask`, hit/miss counters in `/metrics`.
- `POST /feedback` and `rag feedback`: ratings stored with the answer that was shown; helpful rate overall, for answers and refusals, and most downvoted questions.
- Web UI: helpful / not helpful buttons and a cached tag. Docker writes feedback to a `/data` volume and the smoke test covers the cache and feedback.

## 0.5.0 — follow-up questions and prompt-injection defense

- Follow-up questions: `history` in `RagPipeline.ask` and the `/ask` body, `rag chat` (one conversation from stdin) and `rag ask --history`. The rule condenser (`--condense`, `RAG_CONDENSER`, default `rules`) appends the previous question's terms to a follow-up; `--condense claude` rewrites it as a standalone question. Responses carry `condensed_question` and a `condense_ms` timing.
- `evals.followups`: 17 two-turn conversations; offline recall@k 0.800 → 1.000 and answer match 0.667 → 0.733 with the rule condenser, refusal accuracy 0.882 unchanged. CI gate on recall@k ≥ 0.9 and answer match ≥ 0.6.
- Prompt-injection guard (`--guard`, `RAG_GUARD=1`): `rag.safety.InjectionScanner` flags chunks that address the model and the pipeline drops them before generation; `flagged_chunks` in the answer and the API response.
- `evals.injection`: 8 poisoned documents; attack success 0.625 → 0.125 with the guard (instruction attacks 0.667 → 0.000; misinformation 0.500, not covered by design), no clean chunk flagged. CI gate on both.
- Web UI keeps the conversation, sends it as history and shows the condensed query and dropped chunks; the Docker smoke test asks a follow-up.

## 0.4.0 — evaluation rigor and corpus operations

- 95% bootstrap confidence intervals for every rate metric, in the CLI output, the JSON report and the Markdown report.
- `evals.diff`: metric deltas and per-question flips between two eval reports; `--snapshot` writes a compact baseline. CI diffs every run against `evals/baseline.json` and fails on any per-question regression.
- `rag explain`: per-term BM25 contributions for the retrieved chunks.
- Query-coverage refusal (`--min-coverage`, `RAG_MIN_COVERAGE`): with 0.3, refusal accuracy rises by 0.061 in all 12 retrieval configurations (best config 0.909 → 0.970) with no answerable question lost.
- `/ask` returns `coverage` and `refusal_reason` (`weak_evidence`, `low_coverage`, `model`).
- Source filter: `rag ask --source`, `sources` in the `/ask` body, and a document selector in the web UI; unknown sources return HTTP 400.
- Index format v2 stores a sha256 per document; `rag ingest --update` re-chunks only changed files. v1 index files still load.

## 0.3.0 — production touches

- Dockerfile with a prebuilt index, non-root user and health check; `docker-compose.yml`; CI builds the image and smoke-tests `/ask` in the container.
- JSON-lines logging with request ids (`X-Request-ID`), one log line per request and per answer.
- Per-stage timings (`rewrite_ms`, `retrieve_ms`, `generate_ms`) and token/cost accounting for the Claude backend, returned by `/ask`.
- Faithfulness judges (`--judge lexical|claude`) with `faithfulness` and `fully_faithful` metrics in the eval report; CI runs the lexical judge.
- Single-page web UI at `/` and a `/chunks/{id}` endpoint to inspect citations.
- API reads a prebuilt index from `RAG_INDEX` and honors `RAG_REWRITE`.

## 0.2.0 — retrieval quality

- Offline hashing embedder, dense and hybrid (reciprocal rank fusion) retrieval behind `--retriever`.
- Lexical reranker behind `--rerank`, with before/after results.
- Glossary and Claude query rewriting for short queries (`--rewrite`), plus 8 short keyword questions in the eval set.
- Configuration comparison script and per-question Markdown report published to the CI job summary.

## 0.1.0 — core pipeline

- Markdown chunking, BM25 retrieval, threshold refusals, citation validation.
- Offline extractive and Claude backends, CLI, FastAPI service.
- Eval suite (recall@k, MRR, answer match, citation validity, refusal accuracy) with a CI quality gate.

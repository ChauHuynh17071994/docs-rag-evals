"""Search index over chunks, with JSON persistence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .bm25 import BM25
from .chunking import Chunk, chunk_markdown, document_paths, load_corpus, read_document
from .embeddings import DenseIndex, Embedder, HashingEmbedder

RETRIEVERS = ("bm25", "dense", "hybrid")
INDEX_VERSION = 2  # v2 adds per-document content hashes; v1 files still load
RRF_K = 60  # standard constant from Cormack et al. (2009); dampens the weight of top ranks


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # BM25 score (0 when the chunk was found only by dense search)
    dense: float = 0.0  # cosine similarity (0 when dense search is off)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"{len(getattr(self, k))} {k}" for k in ("added", "changed", "removed", "unchanged")]
        return ", ".join(parts)


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: sum 1 / (k + rank) over every ranking a doc appears in."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda s: (-s[1], s[0]))


class Index:
    def __init__(
        self,
        chunks: list[Chunk],
        retriever: str = "bm25",
        embedder: Embedder | None = None,
        hashes: dict[str, str] | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("cannot build an index from zero chunks")
        if retriever not in RETRIEVERS:
            raise ValueError(f"unknown retriever {retriever!r}; choose from {RETRIEVERS}")
        self.chunks = chunks
        self.retriever = retriever
        self.hashes = hashes or {}  # source file name -> sha256 of its text at ingest time
        # The section title is indexed too: headings carry a lot of signal in policy docs.
        texts = [f"{c.title} {c.text}" for c in chunks]
        self._bm25 = BM25(texts)
        self._dense = DenseIndex(texts, embedder or HashingEmbedder()) if retriever != "bm25" else None

    @classmethod
    def from_folder(cls, folder: str | Path, max_chars: int = 800, pack: bool = False, **kwargs) -> Index:
        hashes = {p.name: content_hash(p.read_text(encoding="utf-8")) for p in document_paths(folder)}
        return cls(load_corpus(folder, max_chars, pack), hashes=hashes, **kwargs)

    @classmethod
    def update_from_folder(
        cls, previous: Index, folder: str | Path, max_chars: int = 800, pack: bool = False, **kwargs
    ) -> tuple[Index, IngestReport]:
        """Rebuild ``previous`` against ``folder``, re-chunking only documents whose hash changed.

        Chunk ids are scoped to their file (``<file>#<n>``), so unchanged documents keep
        their ids and every citation into them stays valid.
        """
        report = IngestReport()
        by_source: dict[str, list[Chunk]] = {}
        for chunk in previous.chunks:
            by_source.setdefault(chunk.source, []).append(chunk)
        chunks: list[Chunk] = []
        hashes: dict[str, str] = {}
        for path in document_paths(folder):
            digest = content_hash(path.read_text(encoding="utf-8"))
            hashes[path.name] = digest
            if previous.hashes.get(path.name) == digest and path.name in by_source:
                report.unchanged.append(path.name)
                chunks.extend(by_source[path.name])
                continue
            (report.changed if path.name in by_source else report.added).append(path.name)
            chunks.extend(chunk_markdown(path.name, read_document(path), max_chars, pack))
        report.removed = sorted(set(by_source) - set(hashes))
        return cls(chunks, hashes=hashes, **kwargs), report

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def search(
        self, query: str, k: int = 4, candidates: int = 20, sources: list[str] | None = None
    ) -> list[Hit]:
        """Top-k hits for ``query``; ``sources`` restricts the search to those documents."""
        pool = max(k, candidates)
        allowed: set[int] | None = None
        if sources:
            unknown = set(sources) - set(self.sources)
            if unknown:
                raise ValueError(f"unknown source(s): {', '.join(sorted(unknown))}")
            allowed = {i for i, c in enumerate(self.chunks) if c.source in sources}
            pool = len(self.chunks)  # score everything, then filter: the corpus is small

        def keep(scored: list[tuple[int, float]]) -> dict[int, float]:
            return dict(s for s in scored if allowed is None or s[0] in allowed)

        lexical = keep(self._bm25.search(query, pool))
        if self._dense is None:
            order = list(lexical)
            dense: dict[int, float] = {}
        else:
            dense = keep(self._dense.search(query, pool))
            if self.retriever == "dense":
                order = list(dense)
            else:
                order = [i for i, _ in rrf([list(lexical), list(dense)])]
        return [Hit(self.chunks[i], lexical.get(i, 0.0), dense.get(i, 0.0)) for i in order[:k]]

    def explain(self, query: str, chunk_id: str) -> list[tuple[str, float, int, float]]:
        """BM25 term breakdown of ``query`` against one chunk (see :meth:`BM25.explain`)."""
        position = next((i for i, c in enumerate(self.chunks) if c.id == chunk_id), None)
        if position is None:
            raise KeyError(chunk_id)
        return self._bm25.explain(query, position)

    def get(self, chunk_id: str) -> Chunk | None:
        return next((c for c in self.chunks if c.id == chunk_id), None)

    def save(self, path: str | Path) -> None:
        payload = {
            "version": INDEX_VERSION,
            "documents": self.hashes,
            "chunks": [asdict(c) for c in self.chunks],
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, **kwargs) -> Index:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") not in (1, INDEX_VERSION):
            raise ValueError(f"unsupported index version: {payload.get('version')}")
        hashes = payload.get("documents", {})
        return cls([Chunk(**c) for c in payload["chunks"]], hashes=hashes, **kwargs)

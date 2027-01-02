"""LLM backends.

Every backend receives the question plus the retrieved chunks and must answer using
citations of the form ``[source#n]``. The extractive backend needs no API key, which
keeps tests and the CI eval deterministic and free.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Protocol

from .bm25 import stems
from .chunking import Chunk

SYSTEM_PROMPT = """You answer questions about company policies using ONLY the provided context.

Rules:
- Every factual sentence must end with a citation in square brackets, e.g. [travel-policy.md#2].
- Only cite chunk ids that appear in the context.
- If the context does not contain the answer, reply exactly: I don't know based on the available documents.
- Be concise: at most 3 sentences."""

REFUSAL = "I don't know based on the available documents."

# List prices in USD per million tokens (input, output). Override with RAG_PRICE_IN / RAG_PRICE_OUT
# when a model is missing here or prices change.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-sonnet-4-5": (3.0, 15.0),
    "claude-opus-4-5": (5.0, 25.0),
}


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES_PER_MTOK.get(model, (0.0, 0.0))
    price_in = float(os.environ.get("RAG_PRICE_IN", price_in))
    price_out = float(os.environ.get("RAG_PRICE_OUT", price_out))
    return round((input_tokens * price_in + output_tokens * price_out) / 1_000_000, 6)


class LLM(Protocol):
    name: str

    def answer(self, question: str, context: list[Chunk]) -> str: ...


def generate(llm: LLM, question: str, context: list[Chunk]) -> tuple[str, Usage]:
    """Answer and report token usage. Backends without ``generate`` report zero usage."""
    if hasattr(llm, "generate"):
        return llm.generate(question, context)
    return llm.answer(question, context), Usage()


class TextStream:
    """An answer arriving in pieces. Iterate for the text; ``text`` and ``usage`` are final after."""

    def __init__(self, pieces: Iterator[str], usage: Callable[[], Usage] = Usage) -> None:
        self._pieces = pieces
        self._usage = usage
        self.parts: list[str] = []
        self.usage: Usage | None = None

    def __iter__(self) -> Iterator[str]:
        for piece in self._pieces:
            if piece:
                self.parts.append(piece)
                yield piece
        self.usage = self._usage()

    @property
    def text(self) -> str:
        return "".join(self.parts).strip()


def _words(text: str) -> Iterator[str]:
    for match in re.finditer(r"\S+\s*", text):
        yield match.group()


def stream(llm: LLM, question: str, context: list[Chunk]) -> TextStream:
    """Stream the answer. Backends without ``stream`` answer in one go and are split by word."""
    if hasattr(llm, "stream"):
        return llm.stream(question, context)
    text, usage = generate(llm, question, context)
    return TextStream(_words(text), lambda: usage)


def format_context(context: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.id}] ({c.title})\n{c.text}" for c in context)


class ExtractiveLLM:
    """Offline baseline: returns the context sentence with the most query-term overlap."""

    name = "extractive"

    def answer(self, question: str, context: list[Chunk]) -> str:
        terms = set(stems(question))
        best: tuple[int, str, str] | None = None
        for chunk in context:
            for sentence in re.split(r"(?<=[.!?])\s+", chunk.text):
                overlap = len(terms & set(stems(sentence)))
                if overlap and (best is None or overlap > best[0]):
                    best = (overlap, sentence.strip(), chunk.id)
        if best is None:
            return REFUSAL
        return f"{best[1]} [{best[2]}]"

    def stream(self, question: str, context: list[Chunk]) -> TextStream:
        return TextStream(_words(self.answer(question, context)))


class ClaudeLLM:
    """Claude backend. Requires ANTHROPIC_API_KEY."""

    name = "claude"

    def __init__(self, model: str | None = None, max_tokens: int = 300) -> None:
        import anthropic  # imported lazily so the offline path has no hard dependency

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("RAG_MODEL", "claude-sonnet-4-5")
        self.max_tokens = max_tokens

    def answer(self, question: str, context: list[Chunk]) -> str:
        return self.generate(question, context)[0]

    def _request(self, question: str, context: list[Chunk]) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "system": SYSTEM_PROMPT,
            "messages": [
                {
                    "role": "user",
                    "content": f"Context:\n{format_context(context)}\n\nQuestion: {question}",
                }
            ],
        }

    def _usage(self, message) -> Usage:
        tokens_in, tokens_out = message.usage.input_tokens, message.usage.output_tokens
        return Usage(tokens_in, tokens_out, estimate_cost(self.model, tokens_in, tokens_out))

    def generate(self, question: str, context: list[Chunk]) -> tuple[str, Usage]:
        message = self.client.messages.create(**self._request(question, context))
        text = "".join(b.text for b in message.content if b.type == "text").strip()
        return text, self._usage(message)

    def stream(self, question: str, context: list[Chunk]) -> TextStream:
        """Stream text deltas; usage comes from the final message once the stream ends."""
        final: list = []

        def pieces() -> Iterator[str]:
            with self.client.messages.stream(**self._request(question, context)) as events:
                yield from events.text_stream
                final.append(events.get_final_message())

        return TextStream(pieces(), lambda: self._usage(final[0]) if final else Usage())


def get_llm(backend: str | None = None) -> LLM:
    backend = backend or os.environ.get("RAG_BACKEND", "extractive")
    if backend == "extractive":
        return ExtractiveLLM()
    if backend == "claude":
        return ClaudeLLM()
    raise ValueError(f"unknown backend: {backend}")

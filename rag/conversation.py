"""Condense follow-up questions into standalone queries.

In a conversation the second question often depends on the first:

    user: What is the daily allowance for trips abroad?
    user: And for domestic trips?

"And for domestic trips?" retrieves on "domestic" and "trips" alone and loses
"daily allowance". A condenser turns the follow-up into a standalone question before
retrieval, the classic condense-question step of conversational RAG.

- ``RuleCondenser`` (offline): detects follow-ups (a leading "and" / "what about",
  a pronoun such as "it" or "that", or very few content terms) and appends the content
  terms of the previous user turn that the follow-up does not already contain.
- ``ClaudeCondenser`` (optional): asks Claude to rewrite the follow-up as a standalone
  question. Requires ANTHROPIC_API_KEY.

A question that is not a follow-up passes through unchanged, so a condenser never
hurts single-turn questions.
"""

from __future__ import annotations

import os
import re
from typing import Protocol

from .bm25 import stem, tokenize

FOLLOW_UP_OPENERS = re.compile(r"^\s*(and|also|what about|how about|same for|but|or|then)\b", re.IGNORECASE)
# Words that point back at something said earlier. Most are BM25 stopwords, so the
# raw text is checked rather than the token stream.
ANAPHORA = re.compile(r"\b(it|its|that|this|they|them|those|these|there|one|ones)\b", re.IGNORECASE)


def is_follow_up(question: str, max_terms: int = 2) -> bool:
    """True when ``question`` probably depends on an earlier turn."""
    if FOLLOW_UP_OPENERS.search(question) or ANAPHORA.search(question):
        return True
    return len(tokenize(question)) <= max_terms


class Condenser(Protocol):
    name: str
    # True when ``condense`` returns a well-formed question the generator should see; False
    # when it returns a retrieval query (the follow-up plus carried keywords), in which case
    # the generator gets the user's own question.
    for_generation: bool

    def condense(self, question: str, history: list[str]) -> str: ...


class RuleCondenser:
    """Append the previous turn's content terms to a follow-up question."""

    name = "rules"
    for_generation = False

    def __init__(self, max_terms: int = 2, turns: int = 1) -> None:
        self.max_terms = max_terms
        self.turns = turns

    def condense(self, question: str, history: list[str]) -> str:
        if not history or not is_follow_up(question, self.max_terms):
            return question
        own = {stem(t) for t in tokenize(question)}
        carried: list[str] = []
        for turn in history[-self.turns :]:
            for token in tokenize(turn):
                if stem(token) not in own and token not in carried:
                    carried.append(token)
        if not carried:
            return question
        return f"{question} {' '.join(carried)}"


CONDENSE_PROMPT = """Rewrite the user's last question as one standalone question that can be understood
without the earlier questions. Keep the user's wording where possible, resolve words like "it",
"that" or "and for ...", and output only the rewritten question. If the last question is already
standalone, output it unchanged."""


class ClaudeCondenser:
    name = "claude"
    for_generation = True

    def __init__(self, model: str | None = None, turns: int = 3) -> None:
        import anthropic  # lazy: optional dependency path

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("RAG_MODEL", "claude-sonnet-4-5")
        self.turns = turns

    def condense(self, question: str, history: list[str]) -> str:
        if not history:
            return question
        earlier = "\n".join(f"- {turn}" for turn in history[-self.turns :])
        message = self.client.messages.create(
            model=self.model,
            max_tokens=80,
            temperature=0,
            system=CONDENSE_PROMPT,
            messages=[
                {"role": "user", "content": f"Earlier questions:\n{earlier}\n\nLast question: {question}"}
            ],
        )
        text = "".join(b.text for b in message.content if b.type == "text").strip()
        return text or question


def get_condenser(name: str | None) -> Condenser | None:
    if not name or name == "none":
        return None
    if name == "rules":
        return RuleCondenser()
    if name == "claude":
        return ClaudeCondenser()
    raise ValueError(f"unknown condenser: {name}")

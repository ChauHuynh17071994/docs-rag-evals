"""User feedback on answers: stored as JSON lines, summarised by ``rag feedback``."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path

RATINGS = ("up", "down")


class RecentAnswers:
    """The last ``max_size`` answers by request id, so feedback can be tied to what was shown."""

    def __init__(self, max_size: int = 1000) -> None:
        self.max_size = max_size
        self._items: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, request_id: str, record: dict) -> None:
        with self._lock:
            self._items[request_id] = record
            while len(self._items) > self.max_size:
                self._items.popitem(last=False)

    def get(self, request_id: str) -> dict | None:
        return self._items.get(request_id)


class FeedbackStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, record: dict) -> dict:
        if record.get("rating") not in RATINGS:
            raise ValueError(f"rating must be one of {RATINGS}")
        entry = {"ts": round(time.time(), 3), **record}
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry


def load(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a half-written line from a crash should not hide the rest
    return rows


def summarise(rows: list[dict], top: int = 5) -> dict:
    """Helpful rate overall and per refusal state, and the most downvoted questions."""
    up = sum(r.get("rating") == "up" for r in rows)
    down = sum(r.get("rating") == "down" for r in rows)

    def rate(subset: list[dict]) -> float | None:
        rated = [r for r in subset if r.get("rating") in RATINGS]
        return round(sum(r["rating"] == "up" for r in rated) / len(rated), 3) if rated else None

    downvoted = Counter(
        " ".join(str(r.get("question", "")).lower().split()) for r in rows if r.get("rating") == "down"
    )
    return {
        "n": up + down,
        "up": up,
        "down": down,
        "helpful_rate": rate(rows),
        "helpful_rate_answered": rate([r for r in rows if r.get("refused") is False]),
        "helpful_rate_refused": rate([r for r in rows if r.get("refused") is True]),
        "most_downvoted": [{"question": q, "down": n} for q, n in downvoted.most_common(top) if q],
        "comments": [r["comment"] for r in rows if r.get("rating") == "down" and r.get("comment")][-top:],
    }


def _norm(question: str) -> str:
    return " ".join(str(question).lower().split())


def export_candidates(rows: list[dict], known_questions: list[str] = ()) -> list[dict]:
    """Downvoted questions as eval rows to review, most downvoted first.

    ``gold`` and ``expect`` are left empty: a person has to decide which chunk should have
    been retrieved (or that the question is unanswerable) before the row joins the eval
    set. Questions already in ``known_questions`` are skipped. What the user saw is kept
    under ``review`` so the reviewer does not have to look it up.
    """
    known = {_norm(q) for q in known_questions}
    grouped: dict[str, dict] = {}
    for row in rows:
        if row.get("rating") != "down":
            continue
        key = _norm(row.get("question", ""))
        if not key or key in known:
            continue
        entry = grouped.setdefault(
            key,
            {"question": row.get("question", "").strip(), "downvotes": 0, "comments": [], "last": row},
        )
        entry["downvotes"] += 1
        entry["last"] = row
        if row.get("comment"):
            entry["comments"].append(row["comment"])
    ordered = sorted(grouped.values(), key=lambda e: -e["downvotes"])
    candidates = []
    for n, entry in enumerate(ordered, start=1):
        last = entry["last"]
        candidates.append(
            {
                "id": f"fb{n:02d}",
                "question": entry["question"],
                "gold": [],
                "expect": [],
                "review": {
                    "downvotes": entry["downvotes"],
                    "comments": entry["comments"],
                    "answer": last.get("answer"),
                    "citations": last.get("citations", []),
                    "refused": last.get("refused"),
                },
            }
        )
    return candidates

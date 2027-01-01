"""Markdown-aware chunking.

Documents are split on headings so that every chunk keeps the section it belongs to.
Each chunk gets a stable id ``<file>#<n>`` that the model must use in citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

SUFFIXES = (".md", ".txt", ".html", ".htm")

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    text: str


def chunk_markdown(source: str, markdown: str, max_chars: int = 800, pack: bool = False) -> list[Chunk]:
    """Split a Markdown document into heading-scoped chunks.

    With ``pack`` consecutive sections are merged while the merged text stays within
    ``max_chars``. Policy sections are short (a few sentences), so without packing the
    chunk size is set by the headings and ``max_chars`` only splits the rare long section.
    A packed chunk keeps each section heading inline so the heading terms stay searchable.
    """
    sections: list[tuple[str, list[str]]] = []
    doc_title = source
    current_title = ""
    current_lines: list[str] = []

    for line in markdown.splitlines():
        match = HEADING.match(line)
        if match:
            if current_lines:
                sections.append((current_title, current_lines))
            level, heading = len(match.group(1)), match.group(2).strip()
            if level == 1:
                doc_title = heading
                current_title = heading
            else:
                current_title = f"{doc_title} > {heading}"
            current_lines = []
        elif line.strip():
            current_lines.append(line.strip())
    if current_lines:
        sections.append((current_title, current_lines))

    if pack:
        return _pack(source, doc_title, sections, max_chars)
    chunks: list[Chunk] = []
    for title, lines in sections:
        for piece in _split_long(" ".join(lines), max_chars):
            chunks.append(Chunk(id=f"{source}#{len(chunks)}", source=source, title=title, text=piece))
    return chunks


def _pack(source: str, doc_title: str, sections: list[tuple[str, list[str]]], max_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    titles: list[str] = []
    buf = ""

    def flush() -> None:
        nonlocal buf, titles
        if buf:
            title = titles[0] if len(titles) == 1 else doc_title
            chunks.append(Chunk(id=f"{source}#{len(chunks)}", source=source, title=title, text=buf))
        buf, titles = "", []

    for title, lines in sections:
        heading = title.split(" > ", 1)[1] if " > " in title else ""
        for piece in _split_long(" ".join(lines), max_chars):
            text = f"{heading}: {piece}" if heading else piece
            if buf and len(buf) + len(text) + 1 > max_chars:
                flush()
            buf = f"{buf} {text}".strip()
            titles.append(title)
    flush()
    return chunks


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split on sentence boundaries so no piece exceeds max_chars (unless one sentence does)."""
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces, buf = [], ""
    for sentence in sentences:
        if buf and len(buf) + len(sentence) + 1 > max_chars:
            pieces.append(buf)
            buf = sentence
        else:
            buf = f"{buf} {sentence}".strip()
    if buf:
        pieces.append(buf)
    return pieces


class _HtmlToMarkdown(HTMLParser):
    """Keep headings and block text of an HTML page; drop scripts, styles and navigation."""

    SKIP = {"script", "style", "nav", "header", "footer", "head"}
    BLOCKS = {"p", "li", "td", "th", "div", "section", "article", "br", "tr", "blockquote", "pre"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self._buf: list[str] = []
        self._heading: int | None = None
        self._skip = 0

    def _flush(self) -> None:
        text = " ".join("".join(self._buf).split())
        if text:
            self.lines.append(f"{'#' * self._heading} {text}" if self._heading else text)
        self._buf = []

    def handle_starttag(self, tag, attrs) -> None:
        if tag in self.SKIP:
            self._skip += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self._flush()
            self._heading = int(tag[1])
        elif tag in self.BLOCKS:
            self._flush()

    def handle_endtag(self, tag) -> None:
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif re.fullmatch(r"h[1-6]", tag):
            self._flush()
            self._heading = None
        elif tag in self.BLOCKS:
            self._flush()

    def handle_data(self, data) -> None:
        if not self._skip:
            self._buf.append(data)

    def close(self) -> None:
        super().close()
        self._flush()


def html_to_markdown(html: str) -> str:
    parser = _HtmlToMarkdown()
    parser.feed(html)
    parser.close()
    return "\n".join(parser.lines) + "\n"


def text_to_markdown(name: str, text: str) -> str:
    """Plain text has no headings: the first line becomes the title when it is short."""
    lines = [line.rstrip() for line in text.splitlines()]
    first = next((line for line in lines if line.strip()), "")
    if first and len(first) <= 80 and not first.endswith("."):
        lines.remove(first)
        return f"# {first.strip()}\n" + "\n".join(lines)
    return f"# {Path(name).stem}\n" + "\n".join(lines)


def read_document(path: str | Path) -> str:
    """Read a supported document as Markdown."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in (".html", ".htm"):
        return html_to_markdown(text)
    if suffix == ".txt":
        return text_to_markdown(path.name, text)
    return text


def document_paths(folder: str | Path) -> list[Path]:
    """Supported documents in ``folder`` (Markdown, plain text, HTML), in a deterministic order."""
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)


def load_corpus(folder: str | Path, max_chars: int = 800, pack: bool = False) -> list[Chunk]:
    """Chunk every supported document in a folder, in a deterministic order."""
    chunks: list[Chunk] = []
    for path in document_paths(folder):
        chunks.extend(chunk_markdown(path.name, read_document(path), max_chars, pack))
    return chunks

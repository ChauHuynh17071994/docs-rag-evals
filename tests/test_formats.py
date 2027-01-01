from rag.chunking import document_paths, html_to_markdown, load_corpus, text_to_markdown
from rag.index import Index
from rag.llm import get_llm
from rag.pipeline import RagPipeline

HTML = """<html><head><title>x</title><style>p {color: red}</style></head>
<body><nav>Home | About</nav>
<h1>Parking Policy</h1>
<h2>Permits</h2><p>Employees get a parking permit from the
facilities desk.</p>
<h2>Fees</h2><ul><li>The monthly fee is 40 euros.</li><li>Visitors park for free.</li></ul>
<script>track()</script></body></html>"""


def test_html_keeps_headings_and_text_and_drops_chrome():
    md = html_to_markdown(HTML)
    assert md.splitlines() == [
        "# Parking Policy",
        "## Permits",
        "Employees get a parking permit from the facilities desk.",
        "## Fees",
        "The monthly fee is 40 euros.",
        "Visitors park for free.",
    ]


def test_text_uses_a_short_first_line_as_title():
    titled = text_to_markdown("a.txt", "Canteen Rules\nLunch is served at noon.")
    assert titled.startswith("# Canteen Rules\n")
    assert text_to_markdown("canteen.txt", "Lunch is served at noon.").startswith("# canteen\n")


def test_folder_with_mixed_formats_is_chunked_and_cited(tmp_path):
    (tmp_path / "parking.html").write_text(HTML, encoding="utf-8")
    (tmp_path / "canteen.txt").write_text("Canteen Rules\nLunch is served at noon.\n", encoding="utf-8")
    (tmp_path / "notes.pdf").write_bytes(b"%PDF-1.4")  # unsupported: ignored
    assert [p.name for p in document_paths(tmp_path)] == ["canteen.txt", "parking.html"]

    chunks = load_corpus(tmp_path)
    assert {c.id for c in chunks} == {"canteen.txt#0", "parking.html#0", "parking.html#1"}
    assert chunks[-1].title == "Parking Policy > Fees"

    index = Index.from_folder(tmp_path)
    assert set(index.hashes) == {"canteen.txt", "parking.html"}
    answer = RagPipeline(index, get_llm("extractive"), min_score=0.1).ask("What is the monthly parking fee?")
    assert "40 euros" in answer.text
    assert answer.citations == ["parking.html#1"]
    assert answer.grounded

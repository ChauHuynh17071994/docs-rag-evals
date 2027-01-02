from rag.bm25 import BM25, tokenize
from rag.chunking import chunk_markdown
from rag.index import Index
from rag.llm import REFUSAL, ExtractiveLLM
from rag.pipeline import RagPipeline

DOC = """# Policy

## Hotels
The maximum hotel rate is 160 euros per night.

## Meals
The daily allowance is 52 euros.
"""


def test_chunks_are_scoped_to_headings_with_stable_ids():
    chunks = chunk_markdown("policy.md", DOC)
    assert [c.id for c in chunks] == ["policy.md#0", "policy.md#1"]
    assert chunks[0].title == "Policy > Hotels"
    assert "160 euros" in chunks[0].text


def test_long_sections_are_split_on_sentences():
    text = "# T\n\n" + " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = chunk_markdown("t.md", text, max_chars=200)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is the Hotel rate?") == ["hotel", "rate"]


def test_bm25_ranks_relevant_document_first():
    bm25 = BM25(["hotel rate per night", "daily meal allowance", "password length rules"])
    assert bm25.search("meal allowance")[0][0] == 1
    assert bm25.search("unrelated query terms") == []


def test_index_roundtrip(tmp_path):
    index = Index.from_folder("data/docs")
    path = tmp_path / "index.json"
    index.save(path)
    loaded = Index.load(path)
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]


def test_pipeline_answers_with_valid_citation():
    pipeline = RagPipeline(Index.from_folder("data/docs"), ExtractiveLLM())
    answer = pipeline.ask("What is the daily allowance abroad?")
    assert "52 euros" in answer.text
    assert answer.grounded
    assert answer.citations == ["travel-policy.md#2"]


def test_pipeline_refuses_when_evidence_is_weak():
    pipeline = RagPipeline(Index.from_folder("data/docs"), ExtractiveLLM())
    answer = pipeline.ask("What is the CEO's salary?")
    assert answer.refused
    assert answer.text == REFUSAL


class FakeLLM:
    name = "fake"

    def __init__(self, text):
        self.text = text

    def answer(self, question, context):
        return self.text


def test_citations_outside_retrieved_context_are_flagged():
    pipeline = RagPipeline(Index.from_folder("data/docs"), FakeLLM("Made up. [secret.md#9]"))
    answer = pipeline.ask("What is the daily allowance abroad?")
    assert answer.invalid_citations == ["secret.md#9"]
    assert not answer.grounded


def test_rrf_rewards_documents_ranked_well_by_both_lists():
    from rag.index import rrf

    fused = rrf([[0, 1], [1, 2]])
    assert [d for d, _ in fused] == [1, 0, 2]  # found by both lists beats a single top rank


def test_unknown_retriever_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        Index.from_folder("data/docs", retriever="magic")


def test_hybrid_retrieval_finds_plural_form_bm25_misses():
    question = "What is the minimum password length?"
    assert Index.from_folder("data/docs").search(question) == []
    hits = Index.from_folder("data/docs", retriever="hybrid").search(question)
    assert hits[0].chunk.id == "it-security.md#0"
    assert hits[0].dense > 0


def test_dense_similarity_can_unlock_an_answer_bm25_would_refuse():
    question = "What is the minimum password length?"
    lexical = RagPipeline(Index.from_folder("data/docs"), ExtractiveLLM()).ask(question)
    hybrid = RagPipeline(Index.from_folder("data/docs", retriever="hybrid"), ExtractiveLLM()).ask(question)
    assert lexical.refused
    assert not hybrid.refused and hybrid.citations == ["it-security.md#0"]
    assert hybrid.meta["retriever"] == "hybrid"


def test_extractive_backend_matches_plural_forms():
    from rag.chunking import Chunk

    chunk = Chunk("it.md#0", "it.md", "IT", "Passwords must be at least 14 characters long.")
    assert "14 characters" in ExtractiveLLM().answer("minimum password length", [chunk])


def test_answer_meta_has_stage_timings_and_usage():
    answer = RagPipeline(Index.from_folder("data/docs"), ExtractiveLLM()).ask(
        "How fast must a stolen laptop be reported?"
    )
    timings = answer.meta["timings"]
    assert set(timings) == {"rewrite_ms", "retrieve_ms", "generate_ms"}
    assert all(v >= 0 for v in timings.values())
    assert answer.meta["usage"] == {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}


def test_refusal_skips_generation_timing():
    answer = RagPipeline(Index.from_folder("data/docs"), ExtractiveLLM()).ask("zzz qqq xyzzy")
    assert answer.refused
    assert "generate_ms" not in answer.meta["timings"]


def test_generate_reports_usage_from_backends_that_support_it():
    from rag.llm import Usage, generate

    class MeteredLLM:
        name = "metered"

        def generate(self, question, context):
            return "ok", Usage(120, 30, 0.00081)

    text, usage = generate(MeteredLLM(), "q", [])
    assert text == "ok" and usage.input_tokens == 120 and usage.cost_usd == 0.00081


def test_estimate_cost_uses_price_table_and_env_override(monkeypatch):
    from rag.llm import estimate_cost

    assert estimate_cost("claude-sonnet-4-5", 1_000_000, 0) == 3.0
    assert estimate_cost("unknown-model", 1000, 1000) == 0.0
    monkeypatch.setenv("RAG_PRICE_IN", "2")
    monkeypatch.setenv("RAG_PRICE_OUT", "4")
    assert estimate_cost("unknown-model", 500_000, 250_000) == 2.0


def test_claude_backend_parses_usage_without_network():
    from types import SimpleNamespace

    from rag.llm import ClaudeLLM

    message = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Within 2 hours. [it-security.md#1]")],
        usage=SimpleNamespace(input_tokens=400, output_tokens=20),
    )
    llm = ClaudeLLM.__new__(ClaudeLLM)  # skip __init__: no anthropic client or API key needed
    llm.client = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: message))
    llm.model, llm.max_tokens = "claude-sonnet-4-5", 300
    text, usage = llm.generate("q", [])
    assert text.endswith("[it-security.md#1]")
    assert (usage.input_tokens, usage.output_tokens) == (400, 20)
    assert usage.cost_usd == round((400 * 3 + 20 * 15) / 1_000_000, 6)


def test_coverage_refusal_catches_a_company_name_match():
    index = Index.from_folder("data/docs")
    question = "Which pension provider does Northwind use?"
    loose = RagPipeline(index, ExtractiveLLM()).ask(question)
    assert not loose.refused and loose.meta["coverage"] == 0.25
    strict = RagPipeline(index, ExtractiveLLM(), min_coverage=0.3).ask(question)
    assert strict.refused and strict.meta["refusal_reason"] == "low_coverage"


def test_coverage_refusal_keeps_answerable_questions():
    pipeline = RagPipeline(Index.from_folder("data/docs"), ExtractiveLLM(), min_coverage=0.3)
    answer = pipeline.ask("What is the daily allowance for trips abroad?")
    assert not answer.refused and answer.meta["coverage"] >= 0.5


def test_source_filter_restricts_retrieval():
    index = Index.from_folder("data/docs", retriever="hybrid")
    hits = index.search("How many days", 4, sources=["leave-policy.md"])
    assert hits and all(h.chunk.source == "leave-policy.md" for h in hits)
    assert "travel-policy.md" in index.sources


def test_source_filter_rejects_unknown_documents():
    import pytest

    with pytest.raises(ValueError, match="unknown source"):
        Index.from_folder("data/docs").search("anything", sources=["nope.md"])


def test_source_filter_turns_an_off_topic_question_into_a_refusal():
    pipeline = RagPipeline(Index.from_folder("data/docs"), ExtractiveLLM())
    question = "What is the daily allowance for trips abroad?"
    assert not pipeline.ask(question).refused
    answer = pipeline.ask(question, sources=["it-security.md"])
    assert answer.refused and answer.meta["sources"] == ["it-security.md"]


def test_pack_merges_short_sections_and_keeps_headings_inline():
    from rag.chunking import chunk_markdown

    doc = "# Policy\n## Booking\nBook 14 days ahead.\n## Allowance\nThe daily allowance is 52 euros.\n"
    plain = chunk_markdown("p.md", doc)
    packed = chunk_markdown("p.md", doc, pack=True)
    assert len(plain) == 2 and len(packed) == 1
    assert packed[0].id == "p.md#0"
    assert packed[0].title == "Policy"
    assert packed[0].text == "Booking: Book 14 days ahead. Allowance: The daily allowance is 52 euros."


def test_pack_respects_max_chars():
    from rag.chunking import chunk_markdown

    doc = "# P\n" + "".join(f"## S{i}\nSentence number {i} is here.\n" for i in range(6))
    packed = chunk_markdown("p.md", doc, max_chars=70, pack=True)
    assert len(packed) > 1
    assert all(len(c.text) <= 70 for c in packed)
    assert packed[0].title == "P"


def test_prepare_and_finish_match_ask():
    from rag.index import Index
    from rag.llm import ExtractiveLLM, generate
    from rag.pipeline import RagPipeline

    pipeline = RagPipeline(Index.from_folder("data/docs"), ExtractiveLLM())
    question = "How fast must a stolen laptop be reported?"
    prepared = pipeline.prepare(question)
    assert prepared.refusal is None and prepared.context
    text, usage = generate(pipeline.llm, prepared.generation_question, prepared.context)
    split = pipeline.finish(prepared, text, usage, 0.1)
    whole = pipeline.ask(question)
    assert (split.text, split.citations, split.retrieved) == (whole.text, whole.citations, whole.retrieved)
    assert split.meta["timings"]["generate_ms"] == 0.1


def test_prepare_refuses_weak_evidence_without_generation():
    from rag.index import Index
    from rag.llm import ExtractiveLLM
    from rag.pipeline import RagPipeline

    prepared = RagPipeline(Index.from_folder("data/docs"), ExtractiveLLM()).prepare("zebra quantum saxophone")
    assert prepared.refusal is not None
    assert prepared.refusal.refused and prepared.refusal.meta["refusal_reason"] == "weak_evidence"


def test_extractive_stream_rebuilds_the_answer():
    from rag.llm import stream

    index = Index.from_folder("data/docs")
    question = "How fast must a stolen laptop be reported?"
    context = [h.chunk for h in index.search(question, 4)]
    llm = ExtractiveLLM()
    result = stream(llm, question, context)
    pieces = list(result)
    assert len(pieces) > 3
    assert result.text == llm.answer(question, context)
    assert result.usage is not None and result.usage.output_tokens == 0


def test_backend_without_stream_is_split_by_word():
    from rag.llm import stream

    result = stream(FakeLLM("One two three. [a.md#1]"), "q", [])
    assert list(result) == ["One ", "two ", "three. ", "[a.md#1]"]
    assert result.text == "One two three. [a.md#1]"


def test_claude_stream_yields_deltas_and_final_usage_without_network():
    from types import SimpleNamespace

    from rag.llm import ClaudeLLM

    final = SimpleNamespace(usage=SimpleNamespace(input_tokens=300, output_tokens=12))

    class FakeStream:
        text_stream = iter(["Within ", "2 hours. ", "[it-security.md#1]"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            return final

    seen = {}

    def open_stream(**kwargs):
        seen.update(kwargs)
        return FakeStream()

    llm = ClaudeLLM.__new__(ClaudeLLM)
    llm.client = SimpleNamespace(messages=SimpleNamespace(stream=open_stream))
    llm.model, llm.max_tokens = "claude-sonnet-4-5", 300
    result = llm.stream("q", [])
    assert result.usage is None
    assert list(result) == ["Within ", "2 hours. ", "[it-security.md#1]"]
    assert result.text == "Within 2 hours. [it-security.md#1]"
    assert (result.usage.input_tokens, result.usage.output_tokens) == (300, 12)
    assert seen["temperature"] == 0 and seen["model"] == "claude-sonnet-4-5"

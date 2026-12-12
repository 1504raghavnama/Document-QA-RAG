from app.models.rag import RetrievedChunk
from app.rag.prompts import FALLBACK_ANSWER, build_grounded_prompt
from app.rag.qa import QAPipeline
from tests.conftest import FakeLLM


class StubRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def retrieve(self, question, top_k=None, document_name=None, owners=None):
        self.calls.append((question, top_k, document_name))
        self.owners = owners
        return self.chunks


def _chunk(n: int, text: str = "Refunds within 30 days.") -> RetrievedChunk:
    return RetrievedChunk(chunk_id=f"p.pdf-2-{n}", document_name="p.pdf", page_number=2, text=text, score=0.9)


def test_no_relevant_chunks_returns_fallback_without_llm_call():
    llm = FakeLLM()
    response = QAPipeline(StubRetriever([]), llm).ask("What is the refund window?")

    assert response.answer == FALLBACK_ANSWER
    assert response.grounded is False
    assert response.sources == []
    assert llm.prompts == []


def test_grounded_answer_marks_cited_sources():
    llm = FakeLLM("Refunds are allowed within 30 days [2].")
    response = QAPipeline(StubRetriever([_chunk(1), _chunk(2)]), llm).ask("Refund window?")

    assert response.grounded is True
    assert [s.cited for s in response.sources] == [False, True]
    assert response.sources[1].page_number == 2


def test_model_fallback_reply_is_not_grounded():
    llm = FakeLLM("I don't know based on the provided documents.")
    response = QAPipeline(StubRetriever([_chunk(1)]), llm).ask("Who is the CEO?")

    assert response.grounded is False
    assert response.sources == []


def test_empty_model_reply_falls_back():
    response = QAPipeline(StubRetriever([_chunk(1)]), FakeLLM("  ")).ask("q")
    assert response.answer == FALLBACK_ANSWER


def test_options_are_passed_to_retriever():
    retriever = StubRetriever([])
    QAPipeline(retriever, FakeLLM()).ask("q", top_k=3, document_name="p.pdf", owners=["me", "demo"])
    assert retriever.calls == [("q", 3, "p.pdf")]
    assert retriever.owners == ["me", "demo"]


def test_prompt_contains_numbered_context_and_rules():
    prompt = build_grounded_prompt("Refund window?", [_chunk(1, "Alpha text"), _chunk(2, "Beta text")])

    assert "[1] (source: p.pdf, page 2)\nAlpha text" in prompt
    assert "[2] (source: p.pdf, page 2)\nBeta text" in prompt
    assert FALLBACK_ANSWER in prompt
    assert prompt.rstrip().endswith("Answer:")


def test_fallback_detection_tolerates_variants():
    for reply in (
        "I don’t know based on the provided documents.",
        "I don't know based on the provided documents",
        "I do not know based on the provided documents.",
    ):
        response = QAPipeline(StubRetriever([_chunk(1)]), FakeLLM(reply)).ask("q")
        assert response.grounded is False, reply

import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.eval.dataset import EvalDataset, EvalQuestion, RelevantSource, load_dataset
from app.eval.judge import LLMJudge
from app.eval.metrics import fact_recall, is_relevant, reciprocal_rank, safe_mean, source_recall
from app.eval.runner import EvalRunner, index_corpus
from app.rag.ingestion import IngestionPipeline
from app.rag.qa import QAPipeline
from app.rag.retriever import Retriever
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from tests.conftest import FakeLLM

ROOT = Path(__file__).resolve().parents[2]
REL = [RelevantSource(document_name="a.md")]


# --- Metrics ---

def test_reciprocal_rank_and_hit():
    assert reciprocal_rank([("x.md", 1), ("a.md", 3)], REL) == 0.5
    assert reciprocal_rank([("x.md", 1)], REL) == 0.0


def test_page_specific_relevance():
    relevant = [RelevantSource(document_name="a.pdf", page_number=2)]
    assert is_relevant("a.pdf", 2, relevant)
    assert not is_relevant("a.pdf", 1, relevant)


def test_source_recall_counts_each_expected_source():
    relevant = [RelevantSource(document_name="a.md"), RelevantSource(document_name="b.md")]
    assert source_recall([("a.md", 1), ("a.md", 2)], relevant) == 0.5


def test_fact_recall_is_case_insensitive():
    assert fact_recall("Refunds within 14 Days", ["14 days", "full"]) == 0.5
    assert fact_recall("anything", []) is None


def test_fact_recall_ignores_citations_and_partial_numbers():
    assert fact_recall("Up to three days a week [3].", ["3"]) == 0.0
    assert fact_recall("Carry forward 18 days [1].", ["8"]) == 0.0
    assert fact_recall("Remote work: 3 days per week [2].", ["3"]) == 1.0
    assert fact_recall("Uses AES-256 at rest.", ["aes-256"]) == 1.0


def test_safe_mean_ignores_none():
    assert safe_mean([1.0, None, 0.0]) == 0.5
    assert safe_mean([None]) is None


# --- Dataset ---

def test_builtin_dataset_loads():
    dataset = load_dataset(ROOT / "eval" / "dataset.json")
    assert len(dataset.questions) >= 10
    assert any(not q.answerable for q in dataset.questions)


def test_answerable_question_needs_sources():
    with pytest.raises(ValidationError):
        EvalQuestion(id="q", question="?")


def test_unanswerable_cannot_have_facts():
    with pytest.raises(ValidationError):
        EvalQuestion(id="q", question="?", answerable=False, must_include=["x"])


def test_duplicate_ids_rejected():
    q = {"id": "q", "question": "?", "answerable": False}
    with pytest.raises(ValidationError):
        EvalDataset(name="d", questions=[q, q])


# --- Judge ---

def test_judge_parses_fenced_json():
    reply = 'Sure!\n```json\n{"faithfulness": 5, "relevance": 4, "reason": "ok"}\n```'
    score = LLMJudge(FakeLLM(reply)).score("q", "a", "ctx")
    assert (score.faithfulness, score.relevance) == (5, 4)


@pytest.mark.parametrize("reply", ["no json here", '{"faithfulness": 9, "relevance": 1}', "{bad json}"])
def test_judge_returns_none_on_bad_reply(reply):
    assert LLMJudge(FakeLLM(reply)).score("q", "a", "ctx") is None


# --- Runner (end to end, offline) ---

class EchoLLM:
    """Fake LLM that 'answers' by quoting passage [1] from the prompt, like a grounded model."""

    def __init__(self):
        self.prompts = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        match = re.search(r"\[1\] \(source: [^)]*\)\n(.+?)(?:\n\n\[2\]|\n\nQuestion:)", prompt, re.DOTALL)
        return f"{match.group(1).strip()} [1]" if match else "I don't know based on the provided documents."


def test_runner_on_builtin_corpus(fake_embedder, vector_store):
    names = index_corpus(
        ROOT / "eval" / "corpus",
        IngestionPipeline(DocumentService(), ChunkingService(chunk_size=300, chunk_overlap=30), fake_embedder, vector_store),
    )
    assert set(names) == {"employee_handbook.md", "product_faq.txt", "error_codes.md"}

    retriever = Retriever(fake_embedder, vector_store, top_k=3, min_similarity=0.35, mode="hybrid")
    llm = EchoLLM()
    judge_llm = FakeLLM('{"faithfulness": 5, "relevance": 5}')
    report = EvalRunner(retriever, QAPipeline(retriever, llm), LLMJudge(judge_llm)).run(
        load_dataset(ROOT / "eval" / "dataset.json"), label="hybrid"
    )

    s = report.summary
    assert s.questions == 16 and s.answerable == 13 and s.unanswerable == 3
    assert s.hit_rate >= 0.8  # bag-of-words fake still finds the right document
    assert 0 < s.mrr <= 1
    assert s.citation_accuracy is not None
    assert s.faithfulness == 5.0
    assert json.loads(report.model_dump_json())["label"] == "hybrid"


def test_unanswerable_scoring(fake_embedder, vector_store):
    retriever = Retriever(fake_embedder, vector_store, top_k=3, min_similarity=0.5)
    dataset = EvalDataset(name="d", questions=[EvalQuestion(id="u", question="Who is the CEO?", answerable=False)])

    report = EvalRunner(retriever, QAPipeline(retriever, FakeLLM())).run(dataset, "dense")

    assert report.results[0].refused_correctly is True
    assert report.summary.refusal_accuracy == 1.0
    assert report.summary.hit_rate is None


def test_index_corpus_rejects_empty_folder(tmp_path, fake_embedder, vector_store):
    with pytest.raises(ValueError):
        index_corpus(tmp_path, IngestionPipeline(DocumentService(), ChunkingService(), fake_embedder, vector_store))


def test_api_failure_is_recorded_not_raised(fake_embedder, vector_store):
    from app.core.exceptions import ExternalServiceError
    from tests.conftest import make_chunk

    chunk = make_chunk("refund within 14 days", name="a.md")
    vector_store.add_chunks([chunk], fake_embedder.embed_documents([chunk.text]))

    class OverloadedLLM:
        def generate(self, prompt):
            raise ExternalServiceError("LLM request failed: 503 UNAVAILABLE")

    retriever = Retriever(fake_embedder, vector_store, top_k=3, min_similarity=0.3)
    dataset = EvalDataset(name="d", questions=[
        EvalQuestion(id="q1", question="refund within how many days", relevant=[RelevantSource(document_name="a.md")]),
        EvalQuestion(id="q2", question="Who is the CEO?", answerable=False),
    ])
    seen = []

    report = EvalRunner(retriever, QAPipeline(retriever, OverloadedLLM())).run(
        dataset, "dense", on_progress=lambda done, total, r: seen.append((done, total, r.id))
    )

    assert "503" in report.results[0].error
    assert report.summary.failed == 1
    assert report.summary.hit_rate is None  # failed question excluded from metrics
    assert report.summary.refusal_accuracy == 1.0
    assert seen == [(1, 2, "q1"), (2, 2, "q2")]

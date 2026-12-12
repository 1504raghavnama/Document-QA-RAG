"""Runs an evaluation dataset through the RAG pipeline and computes metrics."""

import time
from pathlib import Path

from pydantic import BaseModel

from app.core.exceptions import ExternalServiceError
from app.eval.dataset import EvalDataset, EvalQuestion
from app.eval.judge import LLMJudge
from app.eval.metrics import fact_recall, is_relevant, reciprocal_rank, safe_mean, source_recall
from app.rag.ingestion import IngestionPipeline
from app.rag.prompts import build_context
from app.rag.qa import QAPipeline
from app.rag.retriever import Retriever
from app.services.loaders import SUPPORTED_EXTENSIONS


class QuestionResult(BaseModel):
    id: str
    question: str
    answerable: bool
    answer: str
    grounded: bool
    retrieved: list[str]  # "document_name p.N" in rank order
    hit: bool | None = None
    reciprocal_rank: float | None = None
    source_recall: float | None = None
    fact_recall: float | None = None
    citation_correct: bool | None = None
    refused_correctly: bool | None = None  # unanswerable questions only
    faithfulness: int | None = None
    relevance: int | None = None
    latency_s: float
    error: str | None = None  # set if Gemini still failed after retries


class EvalSummary(BaseModel):
    questions: int
    failed: int = 0  # questions skipped because of API errors (excluded from metrics)
    answerable: int
    unanswerable: int
    # Retrieval (answerable questions)
    hit_rate: float | None
    mrr: float | None
    source_recall: float | None
    # Answers
    answer_rate: float | None  # answerable questions that got a grounded answer
    fact_recall: float | None
    citation_accuracy: float | None
    refusal_accuracy: float | None  # unanswerable questions correctly refused
    # LLM judge (1-5), only when enabled
    faithfulness: float | None = None
    relevance: float | None = None
    avg_latency_s: float


class EvalReport(BaseModel):
    dataset: str
    label: str  # e.g. "hybrid" or "dense+rerank"
    summary: EvalSummary
    results: list[QuestionResult]


def index_corpus(corpus_dir: str | Path, pipeline: IngestionPipeline) -> list[str]:
    """Ingest every supported file in a folder; returns the document names."""
    files = sorted(p for p in Path(corpus_dir).iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        raise ValueError(f"No supported documents found in {corpus_dir}.")
    return [pipeline.ingest(path).document_name for path in files]


class EvalRunner:
    def __init__(self, retriever: Retriever, qa: QAPipeline, judge: LLMJudge | None = None):
        self.retriever = retriever
        self.qa = qa
        self.judge = judge

    def run(self, dataset: EvalDataset, label: str, on_progress=None) -> EvalReport:
        results = []
        for number, question in enumerate(dataset.questions, start=1):
            result = self._safe_evaluate(question)
            results.append(result)
            if on_progress:
                on_progress(number, len(dataset.questions), result)
        return EvalReport(dataset=dataset.name, label=label, summary=self._summarise(results), results=results)

    def _safe_evaluate(self, item: EvalQuestion) -> QuestionResult:
        """One API failure shouldn't throw away the whole run: record it and move on."""
        try:
            return self._evaluate(item)
        except ExternalServiceError as exc:
            return QuestionResult(
                id=item.id,
                question=item.question,
                answerable=item.answerable,
                answer="",
                grounded=False,
                retrieved=[],
                latency_s=0.0,
                error=str(exc),
            )

    def _evaluate(self, item: EvalQuestion) -> QuestionResult:
        start = time.perf_counter()
        chunks = self.retriever.retrieve(item.question)
        response = self.qa.answer_from_chunks(item.question, chunks)
        latency = time.perf_counter() - start

        retrieved = [(c.document_name, c.page_number) for c in chunks]
        result = QuestionResult(
            id=item.id,
            question=item.question,
            answerable=item.answerable,
            answer=response.answer,
            grounded=response.grounded,
            retrieved=[f"{name} p.{page}" for name, page in retrieved],
            latency_s=round(latency, 3),
        )

        if not item.answerable:
            result.refused_correctly = not response.grounded
            return result

        rr = reciprocal_rank(retrieved, item.relevant)
        result.hit = rr > 0
        result.reciprocal_rank = round(rr, 4)
        result.source_recall = source_recall(retrieved, item.relevant)

        if response.grounded:
            result.fact_recall = fact_recall(response.answer, item.must_include)
            cited = [s for s in response.sources if s.cited]
            result.citation_correct = any(is_relevant(s.document_name, s.page_number, item.relevant) for s in cited)
            if self.judge:
                score = self.judge.score(item.question, response.answer, build_context(chunks))
                if score:
                    result.faithfulness, result.relevance = score.faithfulness, score.relevance
        else:
            # A refusal on an answerable question means none of the facts were given
            result.fact_recall = 0.0 if item.must_include else None
        return result

    @staticmethod
    def _summarise(all_results: list[QuestionResult]) -> EvalSummary:
        # Failed questions are reported but left out of every metric
        results = [r for r in all_results if r.error is None]
        answerable = [r for r in results if r.answerable]
        unanswerable = [r for r in results if not r.answerable]

        def rate(values: list[bool | None]) -> float | None:
            return safe_mean([float(v) for v in values if v is not None])

        return EvalSummary(
            questions=len(all_results),
            failed=len(all_results) - len(results),
            answerable=len(answerable),
            unanswerable=len(unanswerable),
            hit_rate=rate([r.hit for r in answerable]),
            mrr=safe_mean([r.reciprocal_rank for r in answerable]),
            source_recall=safe_mean([r.source_recall for r in answerable]),
            answer_rate=rate([r.grounded for r in answerable]),
            fact_recall=safe_mean([r.fact_recall for r in answerable]),
            citation_accuracy=rate([r.citation_correct for r in answerable]),
            refusal_accuracy=rate([r.refused_correctly for r in unanswerable]),
            faithfulness=safe_mean([r.faithfulness for r in answerable]),
            relevance=safe_mean([r.relevance for r in answerable]),
            avg_latency_s=safe_mean([r.latency_s for r in results]) or 0.0,
        )

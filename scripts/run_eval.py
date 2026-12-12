"""Evaluate the RAG pipeline on a question set (uses real Gemini calls).

Examples:
    python -m scripts.run_eval                                  # built-in set, hybrid
    python -m scripts.run_eval --modes dense hybrid             # compare retrieval modes
    python -m scripts.run_eval --modes hybrid --rerank --judge  # + reranking and LLM judge
    python -m scripts.run_eval --dataset my_set.json --corpus my_docs/

The corpus is indexed once into data/eval (separate from your real index) and
shared by every mode. A JSON report is written to eval/results/.
"""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

from app.core.config import settings
from app.eval.dataset import load_dataset
from app.eval.judge import LLMJudge
from app.eval.runner import EvalReport, EvalRunner, index_corpus
from app.rag.ingestion import IngestionPipeline
from app.rag.qa import QAPipeline
from app.rag.reranker import LLMReranker
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService

# Metrics shown in the console table: (field, label, higher_is_better)
TABLE = [
    ("hit_rate", "Hit rate", True),
    ("mrr", "MRR", True),
    ("source_recall", "Source recall", True),
    ("answer_rate", "Answer rate", True),
    ("fact_recall", "Fact recall", True),
    ("citation_accuracy", "Citation accuracy", True),
    ("refusal_accuracy", "Refusal accuracy", True),
    ("faithfulness", "Faithfulness (1-5)", True),
    ("relevance", "Relevance (1-5)", True),
    ("avg_latency_s", "Avg latency (s)", False),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="eval/dataset.json")
    parser.add_argument("--corpus", default="eval/corpus")
    parser.add_argument("--modes", nargs="+", choices=["dense", "hybrid"], default=["hybrid"])
    parser.add_argument("--rerank", action="store_true", help="Enable Gemini reranking")
    parser.add_argument("--judge", action="store_true", help="Score answers with an LLM judge")
    parser.add_argument("--top-k", type=int, default=settings.top_k)
    parser.add_argument("--out", default="eval/results")
    return parser.parse_args()


def print_table(reports: list[EvalReport]) -> None:
    width = 20
    print("\n" + "Metric".ljust(width) + "".join(r.label.rjust(16) for r in reports))
    print("-" * (width + 16 * len(reports)))
    for field, label, _ in TABLE:
        values = [getattr(r.summary, field) for r in reports]
        if all(v is None for v in values):
            continue
        cells = "".join(("-" if v is None else f"{v:.3f}").rjust(16) for v in values)
        print(label.ljust(width) + cells)


def main() -> None:
    args = parse_args()
    dataset = load_dataset(args.dataset)

    # Fresh, separate index for evaluation
    eval_dir = Path(settings.data_dir) / "eval"
    shutil.rmtree(eval_dir, ignore_errors=True)
    store = VectorStore(eval_dir, collection_name="eval")  # local Qdrant files, separate from your index
    embedder, llm = EmbeddingService(), LLMService()

    documents = index_corpus(args.corpus, IngestionPipeline(DocumentService(), ChunkingService(), embedder, store))
    print(f"Indexed {len(documents)} documents ({store.count()} chunks) from {args.corpus}")

    reports = []
    for mode in args.modes:
        label = mode + ("+rerank" if args.rerank else "")
        retriever = Retriever(
            embedder,
            store,
            top_k=args.top_k,
            min_similarity=settings.min_similarity,
            mode=mode,
            candidate_pool=settings.candidate_pool,
            min_keyword_coverage=settings.min_keyword_coverage,
            reranker=LLMReranker(llm) if args.rerank else None,
        )
        runner = EvalRunner(retriever, QAPipeline(retriever, llm), LLMJudge(llm) if args.judge else None)
        print(f"Running {len(dataset.questions)} questions with {label}...")

        def progress(done: int, total: int, result) -> None:
            status = f"FAILED: {result.error[:80]}" if result.error else "ok"
            print(f"  [{done}/{total}] {result.id} {status}")

        reports.append(runner.run(dataset, label, on_progress=progress))

    print_table(reports)
    for report in reports:
        if report.summary.failed:
            print(f"\nNote: {report.summary.failed} question(s) failed in {report.label} (Gemini errors) "
                  "and were left out of its metrics. Rerun later for complete numbers.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"eval-{datetime.now():%Y%m%d-%H%M%S}.json"
    out_file.write_text(json.dumps([r.model_dump() for r in reports], indent=2), encoding="utf-8")
    print(f"\nFull report: {out_file}")


if __name__ == "__main__":
    main()

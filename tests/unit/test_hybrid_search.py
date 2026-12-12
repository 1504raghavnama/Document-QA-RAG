import pytest

from app.models.rag import RetrievedChunk
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.keyword_index import BM25Index, term_coverage, tokenize
from app.rag.reranker import LLMReranker
from app.rag.retriever import Retriever
from tests.conftest import FakeLLM, make_chunk


# --- Tokenizer / BM25 ---

def test_tokenize_keeps_codes_and_drops_stopwords():
    # Hyphenated codes stay whole and also yield their parts
    assert tokenize("What is error ERR-4012 in v2.1?") == ["error", "err-4012", "err", "4012", "v2.1"]


def test_bm25_prefers_rare_exact_terms():
    index = BM25Index().build([
        ("a", "doc.pdf", "general information about the payment system"),
        ("b", "doc.pdf", "error ERR-4012 means the payment gateway timed out"),
        ("c", "doc.pdf", "payment payment payment overview"),
    ])

    results = index.search("ERR-4012 payment", top_n=3)

    assert results[0][0] == "b"
    assert all(score > 0 for _, score in results)


def test_bm25_filters_by_document_and_ignores_misses():
    index = BM25Index().build([("a", "x.pdf", "refund policy"), ("b", "y.pdf", "refund policy")])

    assert [i for i, _ in index.search("refund", 5, document_name="y.pdf")] == ["b"]
    assert index.search("quantum", 5) == []
    assert BM25Index().search("anything", 5) == []


def test_term_coverage():
    assert term_coverage("refund window days", "refund within 30 days") == pytest.approx(2 / 3)
    assert term_coverage("the a of", "anything") == 0.0


# --- Fusion ---

def test_rrf_rewards_items_ranked_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "e"]])
    assert fused[0] == "b"  # in both lists beats 1st in only one
    assert fused[1] == "a"
    assert set(fused) == {"a", "b", "c", "d", "e"}


# --- Hybrid retriever ---

class BlindEmbedder:
    """Embedder that sees every text as identical: dense search can't tell chunks apart."""

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [0.0, 1.0]  # orthogonal -> cosine 0 for everything


def _index(store, embedder, chunks):
    store.add_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))


def test_hybrid_finds_exact_code_that_dense_misses(vector_store):
    embedder = BlindEmbedder()
    _index(vector_store, embedder, [
        make_chunk("general onboarding notes", n=1),
        make_chunk("ERR-4012 means the payment gateway timed out", n=2),
    ])

    dense = Retriever(embedder, vector_store, top_k=3, min_similarity=0.5, mode="dense")
    hybrid = Retriever(embedder, vector_store, top_k=3, min_similarity=0.5, mode="hybrid")

    assert dense.retrieve("What does ERR-4012 mean?") == []
    hits = hybrid.retrieve("What does ERR-4012 mean?")
    assert [h.chunk_id for h in hits] == ["doc.pdf-1-2"]
    assert hits[0].keyword_score > 0


def test_hybrid_still_returns_semantic_matches(vector_store, fake_embedder):
    _index(vector_store, fake_embedder, [
        make_chunk("refund within 30 days of purchase", n=1),
        make_chunk("parking rules for staff", n=2),
    ])

    hits = Retriever(fake_embedder, vector_store, top_k=3, min_similarity=0.3, mode="hybrid").retrieve("refund purchase")

    assert hits[0].chunk_id == "doc.pdf-1-1"
    assert "doc.pdf-1-2" not in [h.chunk_id for h in hits]


def test_keyword_index_refreshes_after_new_upload(vector_store, fake_embedder):
    retriever = Retriever(fake_embedder, vector_store, top_k=3, min_similarity=0.9, mode="hybrid")
    _index(vector_store, fake_embedder, [make_chunk("alpha topic", n=1)])
    assert retriever.retrieve("zeta-99 code") == []

    _index(vector_store, fake_embedder, [make_chunk("zeta-99 code explained here", n=2)])

    assert [h.chunk_id for h in retriever.retrieve("zeta-99 code")] == ["doc.pdf-1-2"]


def test_hybrid_respects_document_filter(vector_store, fake_embedder):
    _index(vector_store, fake_embedder, [
        make_chunk("refund policy", name="a.pdf"),
        make_chunk("refund policy", name="b.pdf"),
    ])

    hits = Retriever(fake_embedder, vector_store, top_k=5, min_similarity=0.3, mode="hybrid").retrieve(
        "refund policy", document_name="b.pdf"
    )

    assert {h.document_name for h in hits} == {"b.pdf"}


# --- Reranker ---

def _chunks(n):
    return [RetrievedChunk(chunk_id=f"c{i}", document_name="d", page_number=1, text=f"text {i}", score=0.7) for i in range(1, n + 1)]


def test_reranker_applies_model_order_and_drops_omitted():
    reranked = LLMReranker(FakeLLM("[3, 1]")).rerank("q", _chunks(3))
    assert [c.chunk_id for c in reranked] == ["c3", "c1"]


def test_reranker_ignores_bad_numbers_and_duplicates():
    reranked = LLMReranker(FakeLLM("Ranking: [2, 9, 2, 1]")).rerank("q", _chunks(2))
    assert [c.chunk_id for c in reranked] == ["c2", "c1"]


def test_reranker_falls_back_on_unparseable_reply():
    chunks = _chunks(3)
    assert LLMReranker(FakeLLM("no idea")).rerank("q", chunks) == chunks


def test_reranker_falls_back_on_api_error():
    from app.core.exceptions import ExternalServiceError

    class Broken:
        def generate(self, prompt):
            raise ExternalServiceError("down")

    chunks = _chunks(2)
    assert LLMReranker(Broken()).rerank("q", chunks) == chunks


def test_reranker_skips_single_candidate():
    llm = FakeLLM("1")
    LLMReranker(llm).rerank("q", _chunks(1))
    assert llm.prompts == []


def test_retriever_uses_reranker(vector_store, fake_embedder):
    _index(vector_store, fake_embedder, [
        make_chunk("refund rules part one", n=1),
        make_chunk("refund rules part two", n=2),
    ])
    retriever = Retriever(
        fake_embedder, vector_store, top_k=1, min_similarity=0.3, mode="hybrid",
        reranker=LLMReranker(FakeLLM("[2, 1]")),
    )

    hits = retriever.retrieve("refund rules")

    assert len(hits) == 1
    assert hits[0].chunk_id in {"doc.pdf-1-1", "doc.pdf-1-2"}


def test_reranker_empty_list_means_none_relevant():
    assert LLMReranker(FakeLLM("[]")).rerank("q", _chunks(3)) == []


def test_reranker_ignores_numbered_list_prose():
    chunks = _chunks(3)
    # No JSON list -> keep the original order instead of misreading "1." / "2."
    assert LLMReranker(FakeLLM("1. Passage 3\n2. Passage 1")).rerank("q", chunks) == chunks


def test_tokenize_unicode_and_possessives():
    assert tokenize("The company's café नमस्ते") == ["company", "café", "नमस्ते"]


def test_dense_mode_also_reranks(vector_store, fake_embedder):
    _index(vector_store, fake_embedder, [
        make_chunk("refund rules part one", n=1),
        make_chunk("refund rules part two", n=2),
    ])
    llm = FakeLLM("[2, 1]")
    retriever = Retriever(fake_embedder, vector_store, top_k=1, min_similarity=0.3, mode="dense",
                          reranker=LLMReranker(llm))

    # The reranker reply "[2, 1]" means: second candidate first
    candidates = vector_store.search(fake_embedder.embed_query("refund rules"), top_k=20)
    hits = retriever.retrieve("refund rules")

    assert len(llm.prompts) == 1
    assert hits[0].chunk_id == candidates[1].chunk_id


def test_deletion_by_another_store_does_not_crash(tmp_path, fake_embedder):
    from app.rag.vector_store import VectorStore

    first = VectorStore(tmp_path / "db", "shared")
    chunks = [make_chunk("zeta-99 code explained", n=1), make_chunk("other topic", name="b.pdf")]
    first.add_chunks(chunks, fake_embedder.embed_documents([c.text for c in chunks]))
    retriever = Retriever(fake_embedder, first, top_k=3, min_similarity=0.9, mode="hybrid")
    retriever.retrieve("zeta-99")  # warm the BM25 cache

    # A second store object on the same database (like another server instance)
    VectorStore(client=first.client, collection_name="shared").delete_document("doc.pdf")

    assert retriever.retrieve("zeta-99") == []


def test_bm25_cache_rebuilds_if_write_lands_during_build(vector_store, fake_embedder, monkeypatch):
    first = make_chunk("alpha", n=1)
    vector_store.add_chunks([first], fake_embedder.embed_documents([first.text]))

    original = vector_store.all_chunk_texts
    def all_texts_with_concurrent_write():
        data = original()
        monkeypatch.setattr(vector_store, "all_chunk_texts", original)
        late = make_chunk("beta", n=2)
        vector_store.add_chunks([late], fake_embedder.embed_documents([late.text]))
        return data
    monkeypatch.setattr(vector_store, "all_chunk_texts", all_texts_with_concurrent_write)

    vector_store.keyword_index()  # built from stale data
    assert len(vector_store.keyword_index().docs) == 2  # noticed and rebuilt

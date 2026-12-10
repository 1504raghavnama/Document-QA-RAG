from app.rag.retriever import Retriever
from tests.conftest import make_chunk


def test_low_similarity_hits_are_dropped(vector_store, fake_embedder):
    chunks = [make_chunk("refund within 30 days", n=1), make_chunk("parking rules for staff", n=2)]
    vector_store.add_chunks(chunks, fake_embedder.embed_documents([c.text for c in chunks]))

    retriever = Retriever(fake_embedder, vector_store, top_k=5, min_similarity=0.3)
    hits = retriever.retrieve("refund days")

    assert [h.chunk_id for h in hits] == ["doc.pdf-1-1"]


def test_unrelated_question_returns_nothing(vector_store, fake_embedder):
    chunk = make_chunk("refund within 30 days")
    vector_store.add_chunks([chunk], fake_embedder.embed_documents([chunk.text]))

    retriever = Retriever(fake_embedder, vector_store, top_k=5, min_similarity=0.3)

    assert retriever.retrieve("quantum chromodynamics lecture") == []

import pytest

from tests.conftest import make_chunk


def _index(store, embedder, chunks):
    store.add_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))


def test_search_ranks_relevant_chunk_first(vector_store, fake_embedder):
    _index(vector_store, fake_embedder, [
        make_chunk("refund within 30 days of purchase", n=1),
        make_chunk("the office opens at nine in the morning", n=2),
    ])

    hits = vector_store.search(fake_embedder.embed_query("refund purchase days"), top_k=2)

    assert hits[0].chunk_id == "doc.pdf-1-1"
    assert hits[0].score > hits[1].score
    assert 0.0 <= hits[1].score <= 1.0


def test_search_on_empty_store_returns_nothing(vector_store, fake_embedder):
    assert vector_store.search(fake_embedder.embed_query("anything"), top_k=3) == []


def test_filter_by_document(vector_store, fake_embedder):
    _index(vector_store, fake_embedder, [
        make_chunk("refund policy text", name="a.pdf"),
        make_chunk("refund policy text", name="b.pdf"),
    ])

    hits = vector_store.search(fake_embedder.embed_query("refund"), top_k=5, document_name="b.pdf")

    assert [h.document_name for h in hits] == ["b.pdf"]


def test_list_and_delete_documents(vector_store, fake_embedder):
    _index(vector_store, fake_embedder, [
        make_chunk("one", name="a.pdf", n=1),
        make_chunk("two", name="a.pdf", n=2),
        make_chunk("three", name="b.pdf"),
    ])

    assert [(d.document_name, d.chunks) for d in vector_store.list_documents()] == [("a.pdf", 2), ("b.pdf", 1)]
    assert vector_store.delete_document("a.pdf") == 2
    assert vector_store.delete_document("missing.pdf") == 0
    assert vector_store.count() == 1


def test_mismatched_lengths_rejected(vector_store):
    with pytest.raises(ValueError):
        vector_store.add_chunks([make_chunk("x")], [])


def test_large_batches_are_split(vector_store, fake_embedder, monkeypatch):
    from app.rag import vector_store as vs

    monkeypatch.setattr(vs, "SCROLL_PAGE", 3)  # forces several upsert and scroll pages
    chunks = [make_chunk(f"text {i}", n=i) for i in range(1, 8)]

    vector_store.add_chunks(chunks, fake_embedder.embed_documents([c.text for c in chunks]))

    assert vector_store.count() == 7
    assert len(vector_store.all_chunk_texts()) == 7  # scroll pages through all of them

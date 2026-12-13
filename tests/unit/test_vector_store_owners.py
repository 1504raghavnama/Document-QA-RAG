from app.rag.vector_store import DEMO_OWNER, point_id
from tests.conftest import make_chunk


def _add(store, embedder, chunks, owner):
    store.add_chunks(chunks, embedder.embed_documents([c.text for c in chunks]), owner=owner)


def test_owner_filters_search_list_and_keywords(vector_store, fake_embedder):
    _add(vector_store, fake_embedder, [make_chunk("refund policy text", name="a.pdf")], owner="u-1")
    _add(vector_store, fake_embedder, [make_chunk("refund policy text", name="a.pdf")], owner="u-2")
    _add(vector_store, fake_embedder, [make_chunk("refund sample text", name="s.pdf")], owner=DEMO_OWNER)

    query = fake_embedder.embed_query("refund")
    hits = vector_store.search(query, top_k=10, owners=["u-1", DEMO_OWNER])
    assert {h.document_name for h in hits} == {"a.pdf", "s.pdf"}
    assert len(hits) == 2  # u-2's copy is excluded

    keyword_keys = [k for k, _ in vector_store.keyword_index().search("refund", 10, owners=["u-2"])]
    assert len(keyword_keys) == 1 and point_id("u-2", "a.pdf-1-1") in keyword_keys[0]  # u-2's copy only

    assert [(d.document_name, d.shared) for d in vector_store.list_documents(owners=["u-1", DEMO_OWNER])] == [
        ("a.pdf", False), ("s.pdf", True)
    ]
    assert vector_store.count() == 3  # no filter = everything


def test_delete_only_touches_one_owner(vector_store, fake_embedder):
    _add(vector_store, fake_embedder, [make_chunk("x", name="a.pdf")], owner="u-1")
    _add(vector_store, fake_embedder, [make_chunk("x", name="a.pdf")], owner="u-2")

    assert vector_store.delete_document("a.pdf", owner="u-1") == 1
    assert vector_store.count(owners=["u-2"]) == 1


def test_delete_expired_keeps_protected_owners(vector_store, fake_embedder, monkeypatch):
    import time

    _add(vector_store, fake_embedder, [make_chunk("old visitor", name="v.pdf")], owner="u-1")
    _add(vector_store, fake_embedder, [make_chunk("sample", name="s.pdf")], owner=DEMO_OWNER)

    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + 3600)
    assert vector_store.delete_expired(older_than_seconds=600, keep_owners=[DEMO_OWNER]) == 1
    assert vector_store.count() == 1


def test_empty_store_reads_are_safe(vector_store):
    assert vector_store.search([0.1, 0.2], top_k=3) == []
    assert vector_store.list_documents() == []
    assert vector_store.count() == 0
    assert vector_store.delete_document("nope.pdf") == 0
    assert vector_store.get_outlines() == []


def test_outlines_excluded_from_normal_search(vector_store, fake_embedder):
    from app.models.document import DocumentChunk

    text = make_chunk("refund policy details")
    outline = DocumentChunk(chunk_id="doc.pdf-outline", document_name="doc.pdf", page_number=0,
                            text="Document outline refund policy details", kind="outline")
    vector_store.add_chunks([text, outline], fake_embedder.embed_documents([text.text, outline.text]))

    query = fake_embedder.embed_query("refund policy details")
    assert [h.kind for h in vector_store.search(query, top_k=5)] == ["text"]
    assert len(vector_store.search(query, top_k=5, kind=None)) == 2
    assert all(k != point_id("local", "doc.pdf-outline")
               for k, _ in vector_store.keyword_index().search("outline refund", 5))


def test_outline_cap_prefers_own_documents(vector_store, fake_embedder):
    from app.models.document import DocumentChunk
    from app.rag import vector_store as vs

    def outline(name, owner):
        chunk = DocumentChunk(chunk_id=f"{name}-outline", document_name=name, page_number=0,
                              text=f"outline {name}", kind="outline")
        vector_store.add_chunks([chunk], fake_embedder.embed_documents([chunk.text]), owner=owner)

    for i in range(4):
        outline(f"sample{i}.pdf", DEMO_OWNER)
    outline("mine.pdf", "u-1")

    chosen = vector_store.get_outlines(owners=["u-1", DEMO_OWNER])
    assert len(chosen) == vs.MAX_OUTLINES
    assert chosen[0].document_name == "mine.pdf"
    assert len(vector_store.get_outlines(document_name="sample3.pdf", owners=[DEMO_OWNER])) == 1


def test_embedding_size_mismatch_gives_clear_error(vector_store):
    import pytest

    from app.core.exceptions import ConfigurationError

    vector_store.add_chunks([make_chunk("a", n=1)], [[0.1, 0.2, 0.3]])
    with pytest.raises(ConfigurationError, match="3-dimensional|stores 3"):
        vector_store.add_chunks([make_chunk("b", n=2)], [[0.1, 0.2, 0.3, 0.4]])


def test_keyword_index_refreshes_after_max_age(vector_store, fake_embedder, monkeypatch):
    from app.rag import vector_store as vs
    from tests.conftest import qdrant_only

    qdrant_only(vector_store)  # needs two store objects on one database
    _add(vector_store, fake_embedder, [make_chunk("alpha", n=1)], owner="local")
    vector_store.keyword_index()
    # Another instance swaps the content without changing the count
    other = vs.VectorStore(client=vector_store.client, collection_name=vector_store.collection)
    other.delete_document("doc.pdf")
    _add(other, fake_embedder, [make_chunk("zeta", n=1)], owner="local")

    monkeypatch.setattr(vs, "BM25_MAX_AGE_SECONDS", 0)
    assert vector_store.keyword_index().search("zeta", 5)

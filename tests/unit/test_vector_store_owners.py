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

    keyword_keys = {k for k, _ in vector_store.keyword_index().search("refund", 10, owners=["u-2"])}
    assert keyword_keys == {point_id("u-2", "a.pdf-1-1")}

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

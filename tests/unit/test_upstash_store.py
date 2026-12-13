from app.rag.upstash_store import UpstashVectorStore
from tests.conftest import make_chunk
from tests.fake_upstash import FakeUpstashIndex


def _store():
    return UpstashVectorStore(index=FakeUpstashIndex())


def test_scores_are_plain_cosine():
    store = _store()
    store.add_chunks([make_chunk("x")], [[1.0, 0.0]])

    same = store.search([1.0, 0.0], top_k=1)[0].score
    orthogonal = store.search([0.0, 1.0], top_k=1)[0].score

    # Upstash would report 1.0 and 0.5; MIN_SIMILARITY expects 1.0 and 0.0
    assert same == 1.0 and orthogonal == 0.0


def test_document_names_with_quotes_are_safe():
    store = _store()
    name = "Raghav's notes (final).pdf"
    store.add_chunks([make_chunk("text", name=name)], [[1.0, 0.0]], owner="u-1")

    assert [h.document_name for h in store.search([1.0, 0.0], 5, document_name=name, owners=["u-1"])] == [name]
    assert store.delete_document(name, owner="u-1") == 1


def test_empty_owner_list_sees_nothing():
    store = _store()
    store.add_chunks([make_chunk("text")], [[1.0, 0.0]], owner="u-1")
    assert store.search([1.0, 0.0], 5, owners=[]) == []
    assert store.list_documents(owners=[]) == []

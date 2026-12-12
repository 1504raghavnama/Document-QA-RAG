"""Public demo mode: private libraries per browser, shared samples, limits, maintenance."""

import time

import pytest
from fastapi.testclient import TestClient

from app.api import dependencies as deps
from app.core.config import settings
from app.core.rate_limit import limiter
from app.main import app
from app.rag.ingestion import IngestionPipeline
from app.rag.vector_store import DEMO_OWNER
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from tests.conftest import FakeEmbedder, FakeLLM


@pytest.fixture
def demo(tmp_path, monkeypatch, vector_store):
    """Multi-user app with fakes; returns a factory for separate browsers (cookie jars)."""
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "min_similarity", 0.2)
    monkeypatch.setattr(settings, "multi_user", True)
    monkeypatch.setattr(settings, "cron_secret", "s3cret")
    monkeypatch.setattr(settings, "auto_seed_samples", False)
    limiter.reset()

    embedder, llm = FakeEmbedder(), FakeLLM()
    app.dependency_overrides[deps.get_embedding_service] = lambda: embedder
    app.dependency_overrides[deps.get_vector_store] = lambda: vector_store
    app.dependency_overrides[deps.get_llm_service] = lambda: llm

    class Demo:
        store = vector_store
        embedder_ = embedder

        @staticmethod
        def browser() -> TestClient:
            return TestClient(app)  # each TestClient keeps its own cookies

        @staticmethod
        def add_sample(path, name=None):
            pipeline = IngestionPipeline(DocumentService(), ChunkingService(), embedder, vector_store)
            return pipeline.ingest(path, document_name=name, owner=DEMO_OWNER)

    yield Demo
    app.dependency_overrides.clear()
    limiter.reset()


def _upload(client, path, name=None):
    with open(path, "rb") as f:
        return client.post("/documents", files={"file": (name or path.name, f, "application/pdf")})


def _names(client):
    return {d["document_name"]: d["shared"] for d in client.get("/documents").json()}


def test_session_cookie_is_set_once(demo):
    browser = demo.browser()
    first = browser.get("/health")
    assert "rag_session" in first.cookies
    assert "rag_session" not in browser.get("/health").cookies  # reused, not reissued


def test_visitors_cannot_see_each_others_uploads(demo, sample_pdf):
    alice, bob = demo.browser(), demo.browser()
    assert _upload(alice, sample_pdf, "alice.pdf").status_code == 201

    assert "alice.pdf" in _names(alice)
    assert "alice.pdf" not in _names(bob)

    # Bob's questions never retrieve Alice's passages
    body = bob.post("/ask", json={"question": "refund within 30 days of purchase"}).json()
    assert body["grounded"] is False and body["sources"] == []


def test_same_file_name_for_two_visitors(demo, sample_pdf):
    alice, bob = demo.browser(), demo.browser()
    _upload(alice, sample_pdf, "policy.pdf")
    _upload(bob, sample_pdf, "policy.pdf")

    assert bob.delete("/documents/policy.pdf").status_code == 204
    assert "policy.pdf" in _names(alice)  # Alice's copy is untouched


def test_samples_are_shared_and_read_only(demo, sample_pdf):
    demo.add_sample(sample_pdf, "handbook.pdf")
    visitor = demo.browser()

    assert _names(visitor) == {"handbook.pdf": True}
    body = visitor.post("/ask", json={"question": "Can customers request a refund within 30 days?"}).json()
    assert body["grounded"] is True
    assert body["sources"][0]["document_name"] == "handbook.pdf"

    assert visitor.delete("/documents/handbook.pdf").status_code == 404
    assert "handbook.pdf" in _names(demo.browser())


def test_uploads_are_not_kept_on_disk(demo, sample_pdf):
    _upload(demo.browser(), sample_pdf)
    leftovers = list(settings.upload_dir.iterdir()) if settings.upload_dir.exists() else []
    assert leftovers == []


def _ask(browser, ip="1.1.1.1"):
    # Vercel passes the visitor's IP in x-real-ip
    return browser.post("/ask", json={"question": "q"}, headers={"x-real-ip": ip})


def test_ask_rate_limit(demo, monkeypatch):
    monkeypatch.setattr(settings, "ask_limit_per_hour", 2)
    visitor, other = demo.browser(), demo.browser()

    for _ in range(2):
        assert _ask(visitor).status_code == 200
    blocked = _ask(visitor)
    assert blocked.status_code == 429
    assert "Try again in" in blocked.json()["detail"]
    assert int(blocked.headers["Retry-After"]) > 0

    assert _ask(other, ip="2.2.2.2").status_code == 200  # someone else is unaffected


def test_clearing_cookies_does_not_reset_limits(demo, monkeypatch):
    monkeypatch.setattr(settings, "ask_limit_per_hour", 2)
    # A new cookie jar for every request, same IP
    results = [_ask(demo.browser()).status_code for _ in range(4)]
    assert results == [200, 200, 429, 429]


def test_blocked_requests_do_not_use_up_shared_cap(demo, monkeypatch):
    monkeypatch.setattr(settings, "ask_limit_per_hour", 2)
    monkeypatch.setattr(settings, "daily_ask_limit", 5)
    spammer = demo.browser()
    for _ in range(10):
        _ask(spammer)  # 2 allowed, 8 blocked by the personal limit

    assert _ask(demo.browser(), ip="3.3.3.3").status_code == 200


def test_daily_cap_is_shared(demo, monkeypatch):
    monkeypatch.setattr(settings, "daily_ask_limit", 1)
    assert _ask(demo.browser(), ip="1.1.1.1").status_code == 200
    assert _ask(demo.browser(), ip="2.2.2.2").status_code == 429


def test_upload_rate_limit(demo, sample_pdf, monkeypatch):
    monkeypatch.setattr(settings, "upload_limit_per_hour", 1)
    visitor = demo.browser()
    assert _upload(visitor, sample_pdf, "a.pdf").status_code == 201
    assert _upload(visitor, sample_pdf, "b.pdf").status_code == 429


def test_raw_chat_is_disabled(demo):
    assert demo.browser().post("/chat", json={"prompt": "hi"}).status_code == 404


def test_config_endpoint(demo):
    config = demo.browser().get("/config").json()
    assert config["multi_user"] is True
    assert config["upload_ttl_hours"] == settings.upload_ttl_hours
    assert isinstance(config["example_questions"], list) and config["example_questions"]


def test_maintenance_requires_secret(demo):
    browser = demo.browser()
    assert browser.get("/internal/maintenance").status_code == 404
    assert browser.get("/internal/maintenance", headers={"Authorization": "Bearer wrong"}).status_code == 404


def test_maintenance_removes_expired_uploads_but_keeps_samples(demo, sample_pdf, monkeypatch):
    demo.add_sample(sample_pdf, "handbook.pdf")
    visitor = demo.browser()
    _upload(visitor, sample_pdf, "mine.pdf")

    # Pretend a day has passed
    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + 25 * 3600)
    result = visitor.get("/internal/maintenance", headers={"Authorization": "Bearer s3cret"}).json()
    monkeypatch.setattr(time, "time", real_time)

    assert result["removed_chunks"] > 0
    assert _names(visitor) == {"handbook.pdf": True}


def test_oversized_document_refused_before_embedding(demo, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "max_chunks_per_upload", 5)
    big = tmp_path / "big.txt"
    big.write_text("\n\n".join(f"Paragraph {i} " + "word " * 120 for i in range(40)))
    calls_before = demo.embedder_.calls

    response = _upload(demo.browser(), big)

    assert response.status_code == 422
    assert "online demo indexes up to 5" in response.json()["detail"]
    assert demo.embedder_.calls == calls_before  # no paid embedding calls made


def test_secure_cookie_behind_https_proxy(demo):
    response = demo.browser().get("/health", headers={"x-forwarded-proto": "https"})
    assert "secure" in response.headers["set-cookie"].lower()


def test_bundled_samples_seeded_once(demo, monkeypatch):
    from app.rag.samples import reset_seed_state

    monkeypatch.setattr(settings, "auto_seed_samples", True)
    reset_seed_state()
    try:
        first = _names(demo.browser())
        assert first and all(first.values())  # all shared samples
        calls = demo.embedder_.calls
        _names(demo.browser())
        assert demo.embedder_.calls == calls  # not indexed again
    finally:
        reset_seed_state()


def test_no_seeding_when_samples_exist(demo, sample_pdf, monkeypatch):
    from app.rag.samples import reset_seed_state

    monkeypatch.setattr(settings, "auto_seed_samples", True)
    reset_seed_state()
    try:
        demo.add_sample(sample_pdf, "mine.pdf")
        assert _names(demo.browser()) == {"mine.pdf": True}
    finally:
        reset_seed_state()

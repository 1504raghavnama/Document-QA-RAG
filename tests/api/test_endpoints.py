import pytest
from fastapi.testclient import TestClient

from app.api import dependencies as deps
from app.core.config import settings
from app.main import app
from app.rag.prompts import FALLBACK_ANSWER
from tests.conftest import FakeEmbedder, FakeLLM


@pytest.fixture
def client(tmp_path, monkeypatch, vector_store):
    """App wired to fakes and a temp data dir (no network, no real files touched)."""
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "min_similarity", 0.2)

    embedder, llm = FakeEmbedder(), FakeLLM()

    # Swap the real providers for fakes
    app.dependency_overrides[deps.get_embedding_service] = lambda: embedder
    app.dependency_overrides[deps.get_vector_store] = lambda: vector_store
    app.dependency_overrides[deps.get_llm_service] = lambda: llm

    test_client = TestClient(app)
    test_client.llm = llm
    yield test_client
    app.dependency_overrides.clear()


def _upload(client, path, name=None):
    with open(path, "rb") as f:
        return client.post("/documents", files={"file": (name or path.name, f, "application/pdf")})


def test_health(client):
    assert client.get("/health").json() == {"status": "healthy"}


def test_chat(client):
    response = client.post("/chat", json={"prompt": "hello"})
    assert response.json() == {"response": client.llm.reply}


def test_chat_rejects_empty_prompt(client):
    assert client.post("/chat", json={"prompt": ""}).status_code == 422


def test_upload_list_ask_delete_flow(client, sample_pdf):
    upload = _upload(client, sample_pdf)
    assert upload.status_code == 201
    assert upload.json()["pages"] == 2

    assert client.get("/documents").json()[0]["document_name"] == "sample.pdf"

    answer = client.post("/ask", json={"question": "Can customers request a refund within 30 days?"})
    body = answer.json()
    assert answer.status_code == 200
    assert body["grounded"] is True
    assert body["sources"][0]["page_number"] == 2
    assert body["sources"][0]["cited"] is True

    assert client.delete("/documents/sample.pdf").status_code == 204
    assert client.get("/documents").json() == []


def test_ask_with_empty_index_returns_fallback(client):
    body = client.post("/ask", json={"question": "Anything?"}).json()
    assert body == {"answer": FALLBACK_ANSWER, "grounded": False, "sources": []}
    assert client.llm.prompts == []


def test_unsupported_file_type(client, tmp_path):
    bad = tmp_path / "notes.exe"
    bad.write_bytes(b"x")
    assert _upload(client, bad).status_code == 415


def test_path_traversal_name_is_sanitised(client, sample_pdf):
    response = _upload(client, sample_pdf, name="../../evil.pdf")
    assert response.status_code == 201
    assert response.json()["document_name"] == "evil.pdf"
    assert (settings.upload_dir / "evil.pdf").exists()


def test_file_too_large(client, sample_pdf, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    assert _upload(client, sample_pdf).status_code == 413


def test_pdf_without_text_returns_422(client, empty_pdf):
    response = _upload(client, empty_pdf)
    assert response.status_code == 422
    assert "No extractable text" in response.json()["detail"]


def test_delete_unknown_document_returns_404(client):
    assert client.delete("/documents/nope.pdf").status_code == 404


def test_llm_failure_returns_502(client, sample_pdf, monkeypatch):
    from app.core.exceptions import ExternalServiceError

    _upload(client, sample_pdf)

    def boom(prompt):
        raise ExternalServiceError("LLM request failed")

    monkeypatch.setattr(client.llm, "generate", boom)
    response = client.post("/ask", json={"question": "refund within 30 days?"})
    assert response.status_code == 502


def test_whitespace_question_rejected(client):
    assert client.post("/ask", json={"question": "   "}).status_code == 422


def test_ask_can_filter_by_document(client, sample_pdf):
    _upload(client, sample_pdf, name="a.pdf")
    _upload(client, sample_pdf, name="b.pdf")

    body = client.post("/ask", json={"question": "refund within 30 days", "document_name": "b.pdf"}).json()

    assert {s["document_name"] for s in body["sources"]} == {"b.pdf"}


def test_upload_docx_and_ask(client, sample_docx):
    with open(sample_docx, "rb") as f:
        upload = client.post("/documents", files={"file": ("policy.docx", f)})
    assert upload.status_code == 201

    body = client.post("/ask", json={"question": "How many days of paid leave per year?"}).json()
    assert body["grounded"] is True
    assert body["sources"][0]["document_name"] == "policy.docx"


def test_upload_markdown(client, tmp_path):
    md = tmp_path / "faq.md"
    md.write_text("# FAQ\n\nSupport is available 24/7.")
    with open(md, "rb") as f:
        assert client.post("/documents", files={"file": ("faq.md", f)}).status_code == 201


def test_upload_scanned_pdf_reports_ocr_pages(client, scanned_pdf):
    import shutil

    if shutil.which("tesseract") is None:
        pytest.skip("Tesseract not installed")
    response = _upload(client, scanned_pdf)
    assert response.status_code == 201
    assert response.json()["ocr_pages"] == 1


def test_failed_reupload_keeps_previous_file_and_index(client, sample_pdf, empty_pdf):
    _upload(client, sample_pdf, name="policy.pdf")
    stored = (settings.upload_dir / "policy.pdf").read_bytes()

    assert _upload(client, empty_pdf, name="policy.pdf").status_code == 422

    assert (settings.upload_dir / "policy.pdf").read_bytes() == stored
    assert client.get("/documents").json()[0]["chunks"] > 0
    assert [p.name for p in settings.upload_dir.iterdir()] == ["policy.pdf"]  # no temp files left


def test_case_only_name_conflict_rejected(client, sample_pdf):
    _upload(client, sample_pdf, name="Report.pdf")
    assert _upload(client, sample_pdf, name="report.pdf").status_code == 409
    assert _upload(client, sample_pdf, name="Report.pdf").status_code == 201


def test_rerank_setting_adds_llm_call(client, sample_pdf, monkeypatch):
    _upload(client, sample_pdf)
    monkeypatch.setattr(settings, "rerank_enabled", True)
    monkeypatch.setattr(settings, "min_keyword_coverage", 0.0)  # let both pages through

    client.post("/ask", json={"question": "refund within 30 days of purchase"})

    assert len(client.llm.prompts) == 2  # rerank + answer
    assert "Rank the passages" in client.llm.prompts[0]


def test_web_ui_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'id="askForm"' in response.text
    # The page must call the same endpoints the API exposes
    for path in ('"/ask"', '"/documents"'):
        assert path in response.text


def test_web_ui_not_in_api_docs(client):
    assert "/" not in client.get("/openapi.json").json()["paths"]

import pytest

from app.services.document_service import DocumentService

service = DocumentService()


def test_extracts_pages_from_sample_pdf(sample_pdf):
    pages = service.extract_text(sample_pdf)

    assert pages
    for expected_number, page in enumerate(pages, start=1):
        assert page.document_name == "sample.pdf"
        assert page.page_number >= expected_number
        assert page.text


def test_missing_file_raises(tmp_path):
    with pytest.raises(ValueError, match="Unable to read"):
        service.extract_text(tmp_path / "missing.pdf")


def test_pdf_without_text_raises(empty_pdf):
    with pytest.raises(ValueError, match="No extractable text"):
        service.extract_text(empty_pdf)


def test_non_pdf_file_raises(tmp_path):
    bogus = tmp_path / "bogus.pdf"
    bogus.write_text("not a pdf")

    with pytest.raises(ValueError):
        service.extract_text(bogus)

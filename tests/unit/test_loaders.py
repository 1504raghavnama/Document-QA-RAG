import shutil

import pytest

from app.core.exceptions import DocumentProcessingError
from app.services.document_service import DocumentService
from app.services.loaders.base import paginate
from app.services.loaders.pdf_loader import PdfLoader
from app.services.loaders.text_loader import TextLoader

service = DocumentService()
needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract not installed")


# --- Pagination helper ---

def test_paginate_groups_blocks_without_splitting():
    blocks = ["a" * 40, "b" * 40, "c" * 40]

    pages = paginate(blocks, "doc.txt", page_chars=90)

    assert [p.page_number for p in pages] == [1, 2]
    assert pages[0].text == "a" * 40 + "\n\n" + "b" * 40
    assert pages[1].text == "c" * 40


def test_paginate_skips_blank_blocks():
    assert paginate(["", "  ", "\n"], "doc.txt", 100) == []


def test_oversized_block_gets_its_own_page():
    pages = paginate(["short", "x" * 500, "tail"], "doc.txt", page_chars=100)
    assert [len(p.text) for p in pages] == [5, 500, 4]


# --- DOCX ---

def test_docx_paragraphs_and_tables_in_order(sample_docx):
    pages = service.extract_text(sample_docx)
    text = pages[0].text

    assert pages[0].document_name == "policy.docx"
    assert "24 days of paid leave" in text
    assert "Sick | 10" in text
    assert text.index("Leave Policy") < text.index("Sick | 10") < text.index("carried forward")


def test_corrupt_docx_raises(tmp_path):
    bad = tmp_path / "bad.docx"
    bad.write_bytes(b"not a zip")
    with pytest.raises(DocumentProcessingError, match="DOCX"):
        service.extract_text(bad)


def test_empty_docx_raises(tmp_path):
    import docx

    path = tmp_path / "empty.docx"
    docx.Document().save(path)
    with pytest.raises(DocumentProcessingError, match="No extractable text"):
        service.extract_text(path)


# --- TXT / Markdown ---

def test_txt_is_split_into_sections(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(10)))

    pages = TextLoader(page_chars=400).load(path, "notes.txt")

    assert len(pages) > 1
    assert [p.page_number for p in pages] == list(range(1, len(pages) + 1))
    assert all("Paragraph" in p.text for p in pages)


def test_markdown_is_supported(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("# Setup\n\nRun `pip install`.\n\n## Usage\n\nCall the API.")

    pages = service.extract_text(path)

    assert "# Setup" in pages[0].text and "Call the API." in pages[0].text


def test_windows_encoded_text(tmp_path):
    path = tmp_path / "legacy.txt"
    path.write_bytes("Café prices – €5".encode("cp1252"))

    assert service.extract_text(path)[0].text == "Café prices – €5"


def test_utf8_bom_and_crlf(tmp_path):
    path = tmp_path / "win.txt"
    path.write_bytes("﻿Line one\r\n\r\nLine two".encode("utf-8"))

    assert service.extract_text(path)[0].text == "Line one\n\nLine two"


def test_blank_text_file_raises(tmp_path):
    path = tmp_path / "blank.txt"
    path.write_text("   \n\n  ")
    with pytest.raises(DocumentProcessingError):
        service.extract_text(path)


# --- Dispatch ---

def test_unsupported_extension(tmp_path):
    path = tmp_path / "slides.pptx"
    path.write_bytes(b"x")
    with pytest.raises(DocumentProcessingError, match="Unsupported file type"):
        service.extract_text(path)


def test_extension_is_case_insensitive(tmp_path):
    path = tmp_path / "UPPER.TXT"
    path.write_text("hello")
    assert service.extract_text(path)[0].text == "hello"


# --- OCR ---

@needs_tesseract
def test_scanned_pdf_uses_ocr(scanned_pdf):
    pages = service.extract_text(scanned_pdf)

    assert pages[0].ocr is True
    assert "warranty period is two years" in pages[0].text.lower()


def test_scanned_pdf_without_ocr_has_no_text(scanned_pdf):
    with pytest.raises(DocumentProcessingError, match="No extractable text"):
        PdfLoader(ocr_enabled=False).load(scanned_pdf, "scanned.pdf")


def test_text_pdf_skips_ocr(sample_pdf, monkeypatch):
    loader = PdfLoader(ocr_enabled=True)
    monkeypatch.setattr(loader, "_ocr", lambda page: pytest.fail("OCR should not run"))

    pages = loader.load(sample_pdf, "sample.pdf")

    assert all(not p.ocr for p in pages)


def test_missing_tesseract_degrades_gracefully(scanned_pdf, monkeypatch):
    loader = PdfLoader(ocr_enabled=True)
    monkeypatch.setattr(loader, "_has_ocr", lambda: False)

    with pytest.raises(DocumentProcessingError, match="No extractable text"):
        loader.load(scanned_pdf, "scanned.pdf")


def test_utf16_notepad_file(tmp_path):
    path = tmp_path / "unicode.txt"
    path.write_bytes("Hindi: नमस्ते".encode("utf-16"))  # includes BOM

    assert service.extract_text(path)[0].text == "Hindi: नमस्ते"


def test_password_protected_pdf(tmp_path):
    import pymupdf

    path = tmp_path / "locked.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "secret")
        document.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")

    with pytest.raises(DocumentProcessingError, match="password-protected"):
        service.extract_text(path)


def test_docx_merged_cells_and_empty_rows(tmp_path):
    import docx

    document = docx.Document()
    table = document.add_table(rows=3, cols=3)
    header = table.cell(0, 0).merge(table.cell(0, 2))
    header.text = "Quarterly Summary"
    table.cell(1, 0).text, table.cell(1, 1).text, table.cell(1, 2).text = "Q1", "Q2", "Q3"
    path = tmp_path / "merged.docx"
    document.save(path)

    text = service.extract_text(path)[0].text

    assert text.count("Quarterly Summary") == 1
    assert "Q1 | Q2 | Q3" in text
    assert "|  |" not in text


# --- Gemini OCR fallback (servers without Tesseract, e.g. Vercel) ---

class FakeGeminiOCR:
    def __init__(self):
        self.calls = 0

    def image_to_text(self, png_bytes):
        self.calls += 1
        assert png_bytes.startswith(b"\x89PNG")
        return "The warranty period is two years."


def test_gemini_ocr_used_when_tesseract_missing(scanned_pdf, monkeypatch):
    ocr = FakeGeminiOCR()
    loader = PdfLoader(ocr_enabled=True, ocr_engine="auto", gemini_ocr=ocr)
    monkeypatch.setattr(loader, "_has_ocr", lambda: False)

    pages = loader.load(scanned_pdf, "scanned.pdf")

    assert ocr.calls == 1
    assert pages[0].ocr is True and "two years" in pages[0].text


def test_gemini_ocr_refuses_large_scans(tmp_path, scanned_pdf, monkeypatch):
    import pymupdf

    from app.core.config import settings

    big = tmp_path / "big.pdf"
    with pymupdf.open() as out, pymupdf.open(scanned_pdf) as src:
        for _ in range(3):
            out.insert_pdf(src)
        out.save(big)
    monkeypatch.setattr(settings, "ocr_max_gemini_pages", 2)
    ocr = FakeGeminiOCR()
    loader = PdfLoader(ocr_enabled=True, ocr_engine="gemini", gemini_ocr=ocr)

    with pytest.raises(DocumentProcessingError, match="3 scanned pages"):
        loader.load(big, "big.pdf")
    assert ocr.calls == 0  # refused before spending any API calls


def test_tesseract_engine_never_calls_gemini(scanned_pdf, monkeypatch):
    ocr = FakeGeminiOCR()
    loader = PdfLoader(ocr_enabled=True, ocr_engine="tesseract", gemini_ocr=ocr)
    monkeypatch.setattr(loader, "_has_ocr", lambda: False)

    with pytest.raises(DocumentProcessingError):
        loader.load(scanned_pdf, "scanned.pdf")
    assert ocr.calls == 0

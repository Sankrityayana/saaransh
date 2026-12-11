# Tests for saaransh.ingest.
import pytest

from saaransh.ingest import MAX_CHARS, IngestError, read_document


def test_pdf_text_is_extracted(text_pdf):
    doc = read_document(text_pdf)
    assert doc.pages == 2
    assert "INVOICE INV-2024-0042" in doc.text


def test_hyphenated_line_break_is_joined(text_pdf):
    assert "document were delivered" in read_document(text_pdf).text


def test_docx_tables_are_included(docx_file):
    assert "West | 1.2 Cr" in read_document(docx_file).text


def test_plain_text(txt_file):
    assert "Rs 5000" in read_document(txt_file).text


def test_utf16_without_bom(tmp_path):
    path = tmp_path / "nobom.txt"
    path.write_bytes("Hello \u20b9 world".encode("utf-16-le"))
    assert "\u20b9" in read_document(path).text


def test_missing_file(tmp_path):
    with pytest.raises(IngestError, match="[Nn]ot a file"):
        read_document(tmp_path / "nope.pdf")


def test_empty_file(empty_file):
    with pytest.raises(IngestError, match="empty"):
        read_document(empty_file)


def test_disguised_file(fake_pdf):
    with pytest.raises(IngestError, match="signature"):
        read_document(fake_pdf)


def test_unsupported_type(tmp_path):
    path = tmp_path / "x.xlsx"
    path.write_bytes(b"PK\x03\x04")
    with pytest.raises(IngestError, match="unsupported"):
        read_document(path)


def test_encrypted_pdf(locked_pdf):
    with pytest.raises(IngestError, match="password"):
        read_document(locked_pdf)


def test_symlink_is_refused(tmp_path, txt_file):
    link = tmp_path / "link.txt"
    link.symlink_to(txt_file)
    with pytest.raises(IngestError, match="symlink"):
        read_document(link)


def test_scan_needs_ocr_or_is_ocrd(scanned_pdf):
    try:
        read_document(scanned_pdf)
    except IngestError as exc:
        assert "needs OCR" in str(exc)


def test_missing_engine_gives_the_install_message(scanned_pdf, monkeypatch):
    """pytesseract installed but the Tesseract binary absent must not look like a bad page."""
    import pytesseract

    def boom(*args, **kwargs):
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(pytesseract, "image_to_string", boom)
    with pytest.raises(IngestError, match="needs OCR"):
        read_document(scanned_pdf)


def test_caps_agree_with_chunker():
    from saaransh.chunker import CHUNK_OVERLAP, CHUNK_SIZE, MAX_CHUNKS
    assert MAX_CHARS == MAX_CHUNKS * (CHUNK_SIZE - CHUNK_OVERLAP)

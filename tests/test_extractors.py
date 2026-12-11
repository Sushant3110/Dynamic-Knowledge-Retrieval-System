"""Tests for PDF, TXT, and DOCX text extractors."""

from pathlib import Path

from docx import Document
import pymupdf
import pytest

from backend.app.ingestion.extractors import (
    extract_document,
    extract_docx,
    extract_pdf,
    extract_txt,
)


def _create_pdf(path: Path, pages_text: list[str], encrypt_password: str | None = None) -> None:
    """Create a synthetic PDF with one page per text entry."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if encrypt_password:
        doc.save(
            str(path),
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=encrypt_password,
            owner_pw=encrypt_password,
        )
    else:
        doc.save(str(path))
    doc.close()


def _create_image_only_pdf(path: Path) -> None:
    """Create a synthetic PDF containing only a drawn/raster image and no text."""
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
    pix.set_rect(pix.irect, (200, 100, 50))
    page.insert_image(pymupdf.Rect(50, 50, 150, 150), pixmap=pix)
    doc.save(str(path))
    doc.close()


def test_extract_valid_single_and_multipage_pdf(tmp_path: Path) -> None:
    """Valid multi-page PDF preserves text and 1-based page numbers."""
    pdf_path = tmp_path / "leave_policy.pdf"
    _create_pdf(
        pdf_path,
        [
            "Leave Policy 2026: 24 paid leaves.",
            "Carry forward limit is 5 days.",
        ],
    )

    result = extract_pdf(pdf_path, "leave_policy.pdf")

    assert result.source_type == "pdf"
    assert result.original_filename == "leave_policy.pdf"
    assert result.source_location == "pages 1-2"
    assert result.warnings == []
    assert len(result.units) == 2
    assert result.units[0].page_number == 1
    assert "24 paid leaves" in result.units[0].text
    assert result.units[1].page_number == 2
    assert "5 days" in result.units[1].text


def test_extract_partially_extractable_pdf_reports_skipped_pages(tmp_path: Path) -> None:
    """Partially extractable PDF keeps readable pages and warns on empty pages."""
    pdf_path = tmp_path / "partial.pdf"
    _create_pdf(pdf_path, ["Readable page one.", "", "Readable page three."])

    result = extract_pdf(pdf_path, "partial.pdf")

    assert [u.page_number for u in result.units] == [1, 3]
    assert len(result.warnings) == 1
    assert "2" in result.warnings[0]


def test_extract_empty_and_corrupted_pdf_fail(tmp_path: Path) -> None:
    """Empty and corrupted PDFs raise clear ValueError errors."""
    empty_pdf = tmp_path / "empty.pdf"
    _create_pdf(empty_pdf, [""])
    with pytest.raises(ValueError, match="no extractable text"):
        extract_pdf(empty_pdf, "empty.pdf")

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\nnot-a-valid-pdf-body")
    with pytest.raises(ValueError, match="Corrupted or invalid PDF"):
        extract_pdf(corrupt_pdf, "corrupt.pdf")


def test_extract_password_protected_pdf_fails(tmp_path: Path) -> None:
    """Encrypted PDFs are rejected clearly."""
    locked_pdf = tmp_path / "locked.pdf"
    _create_pdf(locked_pdf, ["Secret content"], encrypt_password="secret")

    with pytest.raises(ValueError, match="Password-protected or encrypted"):
        extract_pdf(locked_pdf, "locked.pdf")


def test_extract_image_only_pdf_fails(tmp_path: Path) -> None:
    """Image-only PDFs requiring OCR are rejected clearly."""
    scanned_pdf = tmp_path / "scanned.pdf"
    _create_image_only_pdf(scanned_pdf)

    with pytest.raises(ValueError, match="image-only PDFs requiring OCR"):
        extract_pdf(scanned_pdf, "scanned.pdf")


def test_extract_valid_txt_and_utf8_bom(tmp_path: Path) -> None:
    """TXT extraction preserves line numbers and handles UTF-8 BOM."""
    txt_path = tmp_path / "notes.txt"
    content = "\ufeffFirst line\r\n\r\nThird line\nFourth line"
    txt_path.write_bytes(content.encode("utf-8"))

    result = extract_txt(txt_path, "notes.txt")

    assert result.source_type == "txt"
    assert result.original_filename == "notes.txt"
    assert result.source_location == "lines 1-4"
    assert [(u.line_start, u.text) for u in result.units] == [
        (1, "First line"),
        (3, "Third line"),
        (4, "Fourth line"),
    ]


def test_extract_invalid_txt_encoding_and_empty_fail(tmp_path: Path) -> None:
    """Invalid encodings and empty text files raise ValueError."""
    bad_txt = tmp_path / "bad_encoding.txt"
    bad_txt.write_bytes(b"\xff\xfe\x00\x80invalid-utf8")
    with pytest.raises(ValueError, match="Unsupported text encoding"):
        extract_txt(bad_txt, "bad_encoding.txt")

    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        extract_txt(empty_txt, "empty.txt")


def test_extract_valid_docx_paragraph_order_and_tables(tmp_path: Path) -> None:
    """DOCX extraction preserves paragraph and table order without inventing pages."""
    docx_path = tmp_path / "policy.docx"
    doc = Document()
    doc.add_paragraph("Introduction paragraph.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Year"
    table.cell(0, 1).text = "Leaves"
    table.cell(1, 0).text = "2026"
    table.cell(1, 1).text = "24"
    doc.add_paragraph("Closing paragraph.")
    doc.save(str(docx_path))

    result = extract_docx(docx_path, "policy.docx")

    assert result.source_type == "docx"
    assert len(result.units) == 3
    assert result.units[0].paragraph_index == 1
    assert result.units[0].page_number is None
    assert "Introduction" in result.units[0].text
    assert result.units[1].table_index == 1
    assert "2026 | 24" in result.units[1].text
    assert result.units[2].paragraph_index == 2
    assert "Closing" in result.units[2].text


def test_extract_corrupted_docx_fails(tmp_path: Path) -> None:
    """Corrupted DOCX files raise ValueError."""
    bad_docx = tmp_path / "corrupt.docx"
    bad_docx.write_bytes(b"not a valid zip or docx file")

    with pytest.raises(ValueError, match="Corrupted or invalid DOCX"):
        extract_docx(bad_docx, "corrupt.docx")


def test_extract_document_rejects_unsupported_type(tmp_path: Path) -> None:
    """Dispatcher rejects unsupported extensions."""
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("a,b\n1,2", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported document type"):
        extract_document(csv_file, "csv", "data.csv")

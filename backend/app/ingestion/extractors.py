"""Format-specific document text extractors for PDF, TXT, and DOCX files."""

from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from docx.text.paragraph import Paragraph
from pydantic import BaseModel, Field
import pymupdf


class ExtractedUnit(BaseModel):
    """Single extracted structural unit with source location metadata."""

    text: str
    source_type: str
    source_location: str
    original_filename: str
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    paragraph_index: int | None = None
    table_index: int | None = None


class ExtractionResult(BaseModel):
    """Consistent structured output returned by all format extractors."""

    extracted_text: str
    source_type: str
    source_location: str
    original_filename: str
    warnings: list[str] = Field(default_factory=list)
    units: list[ExtractedUnit]


def extract_pdf(file_path: Path, original_filename: str) -> ExtractionResult:
    """Extract text page by page from a PDF file using PyMuPDF."""
    doc = None
    try:
        try:
            doc = pymupdf.open(str(file_path))
        except Exception as exc:
            raise ValueError("Corrupted or invalid PDF document.") from exc

        if doc.is_encrypted or doc.needs_pass:
            raise ValueError(
                "Password-protected or encrypted PDF documents are not supported."
            )

        if doc.page_count == 0:
            raise ValueError("PDF document contains no pages.")

        units: list[ExtractedUnit] = []
        skipped_pages: list[int] = []
        image_only_pages: list[int] = []

        for page_number in range(1, doc.page_count + 1):
            page = doc.load_page(page_number - 1)
            page_text = page.get_text("text") or ""
            if not page_text.strip():
                skipped_pages.append(page_number)
                if page.get_images(full=True):
                    image_only_pages.append(page_number)
                continue

            units.append(
                ExtractedUnit(
                    text=page_text,
                    source_type="pdf",
                    source_location=f"page {page_number}",
                    original_filename=original_filename,
                    page_number=page_number,
                )
            )

        if not units:
            if image_only_pages:
                raise ValueError(
                    "Scanned or image-only PDFs requiring OCR are not supported "
                    "(no extractable text found)."
                )
            raise ValueError("PDF document contains no extractable text.")

        warnings: list[str] = []
        if skipped_pages:
            page_list = ", ".join(str(p) for p in skipped_pages)
            warnings.append(
                f"Skipped {len(skipped_pages)} page(s) with no extractable text: {page_list}."
            )

        first_page = units[0].page_number
        last_page = units[-1].page_number
        location = (
            f"page {first_page}"
            if first_page == last_page
            else f"pages {first_page}-{last_page}"
        )

        return ExtractionResult(
            extracted_text="\n\n".join(unit.text for unit in units),
            source_type="pdf",
            source_location=location,
            original_filename=original_filename,
            warnings=warnings,
            units=units,
        )
    finally:
        if doc is not None:
            doc.close()


def extract_txt(file_path: Path, original_filename: str) -> ExtractionResult:
    """Extract UTF-8 (with optional BOM) text while preserving line numbers."""
    raw_bytes = file_path.read_bytes()
    if not raw_bytes:
        raise ValueError("Text file is empty.")

    try:
        decoded_text = raw_bytes.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Unsupported text encoding. Only valid UTF-8 (with or without BOM) "
            "text files are supported."
        ) from exc

    normalized_newlines = decoded_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized_newlines.split("\n")

    units: list[ExtractedUnit] = []
    for line_number, line_text in enumerate(lines, start=1):
        if not line_text.strip():
            continue
        units.append(
            ExtractedUnit(
                text=line_text,
                source_type="txt",
                source_location=f"line {line_number}",
                original_filename=original_filename,
                line_start=line_number,
                line_end=line_number,
            )
        )

    if not units:
        raise ValueError("Text file contains no readable text.")

    first_line = units[0].line_start
    last_line = units[-1].line_end
    location = (
        f"line {first_line}"
        if first_line == last_line
        else f"lines {first_line}-{last_line}"
    )

    return ExtractionResult(
        extracted_text=normalized_newlines,
        source_type="txt",
        source_location=location,
        original_filename=original_filename,
        warnings=[],
        units=units,
    )


def extract_docx(file_path: Path, original_filename: str) -> ExtractionResult:
    """Extract paragraphs and tables in document order from a DOCX file."""
    try:
        doc = Document(str(file_path))
    except (PackageNotFoundError, BadZipFile, ValueError, OSError) as exc:
        raise ValueError("Corrupted or invalid DOCX document.") from exc

    units: list[ExtractedUnit] = []
    warnings: list[str] = []

    body = doc.element.body
    if body.xpath(".//*[local-name()='drawing' or local-name()='pict']"):
        warnings.append(
            "Document contains embedded images or drawings which are not extracted."
        )

    paragraph_counter = 0
    table_counter = 0

    for child in body.iterchildren():
        tag_name = child.tag.rsplit("}", maxsplit=1)[-1]
        if tag_name == "p":
            paragraph_counter += 1
            paragraph_text = Paragraph(child, doc).text or ""
            if paragraph_text.strip():
                units.append(
                    ExtractedUnit(
                        text=paragraph_text,
                        source_type="docx",
                        source_location=f"paragraph {paragraph_counter}",
                        original_filename=original_filename,
                        paragraph_index=paragraph_counter,
                    )
                )
        elif tag_name == "tbl":
            table_counter += 1
            table = Table(child, doc)
            row_texts: list[str] = []
            for row in table.rows:
                cell_values = [cell.text.strip() for cell in row.cells]
                if any(cell_values):
                    row_texts.append(" | ".join(cell_values))
            table_text = "\n".join(row_texts)
            if table_text.strip():
                units.append(
                    ExtractedUnit(
                        text=table_text,
                        source_type="docx",
                        source_location=f"table {table_counter}",
                        original_filename=original_filename,
                        table_index=table_counter,
                    )
                )

    if not units:
        raise ValueError("DOCX document contains no extractable text.")

    location_parts: list[str] = []
    if paragraph_counter:
        location_parts.append(f"paragraphs 1-{paragraph_counter}")
    if table_counter:
        location_parts.append(f"tables 1-{table_counter}")
    location = ", ".join(location_parts) if location_parts else "document body"

    return ExtractionResult(
        extracted_text="\n\n".join(unit.text for unit in units),
        source_type="docx",
        source_location=location,
        original_filename=original_filename,
        warnings=warnings,
        units=units,
    )


def extract_document(
    file_path: Path, file_type: str, original_filename: str
) -> ExtractionResult:
    """Dispatch text extraction based on the validated file type."""
    normalized_type = file_type.lower().lstrip(".")
    if normalized_type == "pdf":
        return extract_pdf(file_path, original_filename)
    if normalized_type == "txt":
        return extract_txt(file_path, original_filename)
    if normalized_type == "docx":
        return extract_docx(file_path, original_filename)
    raise ValueError(f"Unsupported document type: {file_type}")

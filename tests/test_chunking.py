"""Tests for token-aware recursive text chunking."""

from pathlib import Path
from unittest.mock import patch

import pytest
from tokenizers import Tokenizer

from backend.app.ingestion.chunking import (
    build_token_counter,
    chunk_extracted_units,
    load_tokenizer,
)
from backend.app.ingestion.extractors import ExtractedUnit

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


def _pdf_unit(text: str, page_number: int = 1) -> ExtractedUnit:
    return ExtractedUnit(
        text=text,
        source_type="pdf",
        source_location=f"page {page_number}",
        original_filename="sample.pdf",
        page_number=page_number,
    )


def _txt_unit(text: str, line_number: int) -> ExtractedUnit:
    return ExtractedUnit(
        text=text,
        source_type="txt",
        source_location=f"line {line_number}",
        original_filename="sample.txt",
        line_start=line_number,
        line_end=line_number,
    )


def _docx_paragraph_unit(text: str, paragraph_index: int) -> ExtractedUnit:
    return ExtractedUnit(
        text=text,
        source_type="docx",
        source_location=f"paragraph {paragraph_index}",
        original_filename="sample.docx",
        paragraph_index=paragraph_index,
    )


def test_short_document_produces_single_chunk() -> None:
    """Short document produces a single deterministic chunk with metadata."""
    units = [_pdf_unit("Employees receive 24 paid leaves annually.", page_number=2)]

    chunks = chunk_extracted_units(
        units,
        document_id="doc-1",
        version_id="ver-1",
        version_number=1,
        original_filename="sample.pdf",
        file_type="pdf",
        chunk_size=220,
        chunk_overlap=40,
        embedding_model=LOCAL_TOKENIZER,
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "ver-1-0001"
    assert chunk.chunk_index == 1
    assert chunk.page_number == 2
    assert chunk.token_count > 0
    assert chunk.token_count <= 220


def test_long_document_respects_token_limit_and_overlap() -> None:
    """Long text is split into overlapping chunks all within chunk_size tokens."""
    words = [f"word{i}" for i in range(1, 140)]
    long_text = " ".join(words)
    units = [_pdf_unit(long_text, page_number=1)]

    chunks = chunk_extracted_units(
        units,
        document_id="doc-long",
        version_id="ver-long",
        version_number=1,
        original_filename="long.pdf",
        file_type="pdf",
        chunk_size=40,
        chunk_overlap=10,
        embedding_model=LOCAL_TOKENIZER,
    )

    assert len(chunks) > 3
    assert all(0 < c.token_count <= 40 for c in chunks)
    assert [c.chunk_id for c in chunks] == [
        f"ver-long-{i:04d}" for i in range(1, len(chunks) + 1)
    ]
    # Verify overlap exists between consecutive chunks
    first_tail_word = chunks[0].text.split()[-1]
    assert first_tail_word in chunks[1].text


def test_txt_and_docx_preserve_source_ranges_and_overlap() -> None:
    """TXT and DOCX chunks preserve accurate line/paragraph start and end ranges."""
    txt_units = [
        _txt_unit(" ".join(f"alpha{i}" for i in range(12)), line_number=1),
        _txt_unit(" ".join(f"beta{i}" for i in range(12)), line_number=2),
        _txt_unit(" ".join(f"gamma{i}" for i in range(12)), line_number=4),
    ]
    txt_chunks = chunk_extracted_units(
        txt_units,
        document_id="doc-txt",
        version_id="ver-txt",
        version_number=1,
        original_filename="notes.txt",
        file_type="txt",
        chunk_size=26,
        chunk_overlap=13,
        embedding_model=LOCAL_TOKENIZER,
    )

    assert len(txt_chunks) >= 2
    assert txt_chunks[0].line_start == 1
    assert txt_chunks[0].line_end == 2
    assert txt_chunks[1].line_start == 2
    assert txt_chunks[1].line_end == 4

    docx_units = [
        _docx_paragraph_unit(" ".join(f"paraone{i}" for i in range(12)), 1),
        _docx_paragraph_unit(" ".join(f"paratwo{i}" for i in range(12)), 2),
        _docx_paragraph_unit(" ".join(f"parathree{i}" for i in range(12)), 3),
    ]
    docx_chunks = chunk_extracted_units(
        docx_units,
        document_id="doc-docx",
        version_id="ver-docx",
        version_number=1,
        original_filename="policy.docx",
        file_type="docx",
        chunk_size=26,
        chunk_overlap=13,
        embedding_model=LOCAL_TOKENIZER,
    )

    assert len(docx_chunks) >= 2
    assert docx_chunks[0].paragraph_start == 1
    assert docx_chunks[0].paragraph_end == 2
    assert docx_chunks[1].paragraph_start == 2
    assert docx_chunks[1].paragraph_end == 3


def test_whitespace_only_input_returns_empty_list() -> None:
    """Whitespace-only extracted units produce zero chunks."""
    chunks = chunk_extracted_units(
        [_pdf_unit("   \n\t  ", page_number=1)],
        document_id="doc-empty",
        version_id="ver-empty",
        version_number=1,
        original_filename="empty.pdf",
        file_type="pdf",
        embedding_model=LOCAL_TOKENIZER,
    )
    assert chunks == []


def test_deterministic_chunk_ordering_and_ids() -> None:
    """Running chunking twice on the same input returns identical IDs and text."""
    units = [_pdf_unit("Policy rule one.\n\nPolicy rule two.", page_number=1)]
    first = chunk_extracted_units(
        units,
        document_id="doc-a",
        version_id="ver-a",
        version_number=1,
        original_filename="a.pdf",
        file_type="pdf",
        embedding_model=LOCAL_TOKENIZER,
    )
    second = chunk_extracted_units(
        units,
        document_id="doc-a",
        version_id="ver-a",
        version_number=1,
        original_filename="a.pdf",
        file_type="pdf",
        embedding_model=LOCAL_TOKENIZER,
    )
    assert first == second


def test_invalid_chunking_configuration_raises_value_error() -> None:
    """Invalid chunk size, overlap, or exceeding embedding budget raises ValueError."""
    units = [_pdf_unit("Hello world.", page_number=1)]

    with pytest.raises(ValueError, match="positive"):
        chunk_extracted_units(
            units,
            document_id="d",
            version_id="v",
            version_number=1,
            original_filename="a.pdf",
            file_type="pdf",
            chunk_size=0,
            chunk_overlap=0,
            embedding_model=LOCAL_TOKENIZER,
        )

    with pytest.raises(ValueError, match="smaller than chunk_size"):
        chunk_extracted_units(
            units,
            document_id="d",
            version_id="v",
            version_number=1,
            original_filename="a.pdf",
            file_type="pdf",
            chunk_size=50,
            chunk_overlap=50,
            embedding_model=LOCAL_TOKENIZER,
        )

    with pytest.raises(ValueError, match="exceeds the embedding input limit"):
        chunk_extracted_units(
            units,
            document_id="d",
            version_id="v",
            version_number=1,
            original_filename="a.pdf",
            file_type="pdf",
            chunk_size=255,
            chunk_overlap=20,
            embedding_model=LOCAL_TOKENIZER,
        )


def test_tokenizer_download_failure_raises_clear_error() -> None:
    """Missing/offline tokenizer download errors surface a clear RuntimeError."""
    load_tokenizer.cache_clear()
    with patch(
        "backend.app.ingestion.chunking.Tokenizer.from_pretrained",
        side_effect=OSError("Offline mode"),
    ):
        with pytest.raises(RuntimeError, match="Unable to load tokenizer"):
            load_tokenizer("missing-offline-model")
    load_tokenizer.cache_clear()


def test_local_tokenizer_token_counter() -> None:
    """Token counter counts WordPiece tokens accurately without network access."""
    tokenizer = load_tokenizer(LOCAL_TOKENIZER)
    counter = build_token_counter(tokenizer)
    assert counter("") == 0
    assert counter("one two three") == 3


def test_load_tokenizer_disables_padding_and_truncation(tmp_path: Path) -> None:
    """load_tokenizer must disable any baked-in padding/truncation in tokenizer.json."""
    padded_tok = Tokenizer.from_file(LOCAL_TOKENIZER)
    padded_tok.enable_padding(length=128)
    padded_tok.enable_truncation(max_length=128)
    padded_path = tmp_path / "padded_tokenizer.json"
    padded_tok.save(str(padded_path))

    load_tokenizer.cache_clear()
    loaded = load_tokenizer(str(padded_path))
    counter = build_token_counter(loaded)

    assert loaded.padding is None
    assert loaded.truncation is None
    assert counter("short text") == 2
    assert counter(" ".join(f"w{i}" for i in range(180))) == 180
    load_tokenizer.cache_clear()

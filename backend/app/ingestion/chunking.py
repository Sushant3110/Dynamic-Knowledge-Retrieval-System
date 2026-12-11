"""Token-aware recursive text chunking with source location preservation."""

from functools import lru_cache
import logging
from pathlib import Path
from typing import Callable

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

from backend.app.config import MAX_CHUNK_TOKEN_BUDGET
from backend.app.ingestion.extractors import ExtractedUnit
from backend.app.ingestion.preprocessing import preprocess_text

logger = logging.getLogger(__name__)

_DEFAULT_TOKENIZER_MAP = {
    "all-minilm-l6-v2": "sentence-transformers/all-MiniLM-L6-v2",
}


class DocumentChunk(BaseModel):
    """Structured chunk output ready for local storage and future embedding."""

    chunk_id: str
    document_id: str
    version_id: str
    version_number: int
    original_filename: str
    file_type: str
    chunk_index: int
    text: str
    token_count: int
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    paragraph_start: int | None = None
    paragraph_end: int | None = None
    table_indices: list[int] = Field(default_factory=list)


def resolve_tokenizer_name(embedding_model: str) -> str:
    """Resolve a short embedding model name to its Hugging Face tokenizer repo ID."""
    cleaned = embedding_model.strip()
    if "/" in cleaned:
        return cleaned
    return _DEFAULT_TOKENIZER_MAP.get(cleaned.lower(), cleaned)


@lru_cache(maxsize=4)
def load_tokenizer(embedding_model: str = "all-MiniLM-L6-v2") -> Tokenizer:
    """Load the Hugging Face WordPiece tokenizer without loading PyTorch.

    Disables built-in padding and truncation so token counting reflects the
    true unpadded token length of any text span.
    """
    candidate = Path(embedding_model)
    try:
        if candidate.is_file():
            tokenizer = Tokenizer.from_file(str(candidate))
        else:
            repo_id = resolve_tokenizer_name(embedding_model)
            tokenizer = Tokenizer.from_pretrained(repo_id)
        tokenizer.no_padding()
        tokenizer.no_truncation()
        return tokenizer
    except Exception as exc:
        logger.error("Failed to load tokenizer for '%s': %s", embedding_model, exc)
        raise RuntimeError(
            f"Unable to load tokenizer for '{embedding_model}'. "
            "Ensure tokenizer files are cached locally or internet access is available."
        ) from exc


def build_token_counter(tokenizer: Tokenizer) -> Callable[[str], int]:
    """Return a function counting non-special WordPiece tokens for a string."""

    def count_tokens(text: str) -> int:
        if not text:
            return 0
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count_tokens


def validate_chunking_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunk size and overlap against the embedding token budget."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")
    if chunk_size > MAX_CHUNK_TOKEN_BUDGET:
        raise ValueError(
            f"chunk_size ({chunk_size}) exceeds the embedding input limit "
            f"({MAX_CHUNK_TOKEN_BUDGET} content tokens)."
        )


def _join_txt_units(units: list[ExtractedUnit]) -> str:
    """Join TXT line units preserving blank-line paragraph boundaries."""
    parts: list[str] = []
    for idx, unit in enumerate(units):
        if idx > 0:
            prev_end = units[idx - 1].line_end or 0
            curr_start = unit.line_start or 0
            separator = "\n\n" if curr_start > prev_end + 1 else "\n"
            parts.append(separator)
        parts.append(unit.text)
    return "".join(parts)


def _join_docx_units(units: list[ExtractedUnit]) -> str:
    """Join DOCX paragraph and table units with paragraph breaks."""
    return "\n\n".join(unit.text for unit in units)


def _select_overlap_tail(
    units: list[ExtractedUnit],
    join_fn: Callable[[list[ExtractedUnit]], str],
    token_counter: Callable[[str], int],
    chunk_overlap: int,
) -> list[ExtractedUnit]:
    """Select trailing units whose combined tokens fit within chunk_overlap."""
    if chunk_overlap <= 0 or len(units) <= 1:
        return []

    selected: list[ExtractedUnit] = []
    for unit in reversed(units):
        candidate = [unit, *selected]
        if token_counter(join_fn(candidate)) <= chunk_overlap:
            selected = candidate
        else:
            break
    return selected


def _build_chunk(
    *,
    document_id: str,
    version_id: str,
    version_number: int,
    original_filename: str,
    file_type: str,
    chunk_index: int,
    text: str,
    token_counter: Callable[[str], int],
    page_number: int | None = None,
    line_start: int | None = None,
    line_end: int | None = None,
    paragraph_start: int | None = None,
    paragraph_end: int | None = None,
    table_indices: list[int] | None = None,
) -> DocumentChunk:
    """Create a DocumentChunk with deterministic chunk_id and computed token count."""
    return DocumentChunk(
        chunk_id=f"{version_id}-{chunk_index:04d}",
        document_id=document_id,
        version_id=version_id,
        version_number=version_number,
        original_filename=original_filename,
        file_type=file_type,
        chunk_index=chunk_index,
        text=text,
        token_count=token_counter(text),
        page_number=page_number,
        line_start=line_start,
        line_end=line_end,
        paragraph_start=paragraph_start,
        paragraph_end=paragraph_end,
        table_indices=table_indices or [],
    )


def _chunk_pdf_units(
    units: list[ExtractedUnit],
    splitter: RecursiveCharacterTextSplitter,
    token_counter: Callable[[str], int],
    *,
    document_id: str,
    version_id: str,
    version_number: int,
    original_filename: str,
) -> list[DocumentChunk]:
    """Chunk PDF pages independently so every chunk keeps a reliable page number."""
    chunks: list[DocumentChunk] = []
    for unit in units:
        for piece in splitter.split_text(unit.text):
            cleaned_piece = piece.strip()
            if not cleaned_piece:
                continue
            chunks.append(
                _build_chunk(
                    document_id=document_id,
                    version_id=version_id,
                    version_number=version_number,
                    original_filename=original_filename,
                    file_type="pdf",
                    chunk_index=len(chunks) + 1,
                    text=cleaned_piece,
                    token_counter=token_counter,
                    page_number=unit.page_number,
                )
            )
    return chunks


def _chunk_grouped_units(
    units: list[ExtractedUnit],
    splitter: RecursiveCharacterTextSplitter,
    token_counter: Callable[[str], int],
    *,
    file_type: str,
    chunk_size: int,
    chunk_overlap: int,
    document_id: str,
    version_id: str,
    version_number: int,
    original_filename: str,
) -> list[DocumentChunk]:
    """Group adjacent TXT or DOCX units into token-bounded chunks with accurate ranges."""
    join_fn = _join_txt_units if file_type == "txt" else _join_docx_units
    chunks: list[DocumentChunk] = []
    buffer: list[ExtractedUnit] = []

    def flush_buffer(buf: list[ExtractedUnit]) -> None:
        if not buf:
            return
        text = join_fn(buf).strip()
        if not text:
            return

        line_starts = [u.line_start for u in buf if u.line_start is not None]
        line_ends = [u.line_end for u in buf if u.line_end is not None]
        para_indices = [u.paragraph_index for u in buf if u.paragraph_index is not None]
        table_indices = [u.table_index for u in buf if u.table_index is not None]

        chunks.append(
            _build_chunk(
                document_id=document_id,
                version_id=version_id,
                version_number=version_number,
                original_filename=original_filename,
                file_type=file_type,
                chunk_index=len(chunks) + 1,
                text=text,
                token_counter=token_counter,
                line_start=min(line_starts) if line_starts else None,
                line_end=max(line_ends) if line_ends else None,
                paragraph_start=min(para_indices) if para_indices else None,
                paragraph_end=max(para_indices) if para_indices else None,
                table_indices=table_indices,
            )
        )

    for unit in units:
        if token_counter(unit.text) > chunk_size:
            flush_buffer(buffer)
            buffer = []
            for piece in splitter.split_text(unit.text):
                cleaned_piece = piece.strip()
                if not cleaned_piece:
                    continue
                chunks.append(
                    _build_chunk(
                        document_id=document_id,
                        version_id=version_id,
                        version_number=version_number,
                        original_filename=original_filename,
                        file_type=file_type,
                        chunk_index=len(chunks) + 1,
                        text=cleaned_piece,
                        token_counter=token_counter,
                        line_start=unit.line_start,
                        line_end=unit.line_end,
                        paragraph_start=unit.paragraph_index,
                        paragraph_end=unit.paragraph_index,
                        table_indices=(
                            [unit.table_index] if unit.table_index is not None else []
                        ),
                    )
                )
            continue

        candidate = [*buffer, unit]
        if buffer and token_counter(join_fn(candidate)) > chunk_size:
            flush_buffer(buffer)
            tail = _select_overlap_tail(buffer, join_fn, token_counter, chunk_overlap)
            while tail and token_counter(join_fn([*tail, unit])) > chunk_size:
                tail = tail[1:]
            buffer = [*tail, unit]
        else:
            buffer = candidate

    flush_buffer(buffer)
    return chunks


def chunk_extracted_units(
    units: list[ExtractedUnit],
    *,
    document_id: str,
    version_id: str,
    version_number: int,
    original_filename: str,
    file_type: str,
    chunk_size: int = 220,
    chunk_overlap: int = 40,
    embedding_model: str = "all-MiniLM-L6-v2",
    token_counter: Callable[[str], int] | None = None,
) -> list[DocumentChunk]:
    """Preprocess and split extracted document units into token-bounded chunks."""
    validate_chunking_params(chunk_size, chunk_overlap)

    cleaned_units: list[ExtractedUnit] = []
    for unit in units:
        cleaned = preprocess_text(unit.text)
        if cleaned:
            cleaned_units.append(unit.model_copy(update={"text": cleaned}))

    if not cleaned_units:
        return []

    counter = token_counter or build_token_counter(load_tokenizer(embedding_model))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=counter,
        separators=["\n\n", "\n", " ", ""],
    )

    normalized_type = file_type.lower().lstrip(".")
    if normalized_type == "pdf":
        return _chunk_pdf_units(
            cleaned_units,
            splitter,
            counter,
            document_id=document_id,
            version_id=version_id,
            version_number=version_number,
            original_filename=original_filename,
        )

    return _chunk_grouped_units(
        cleaned_units,
        splitter,
        counter,
        file_type=normalized_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        document_id=document_id,
        version_id=version_id,
        version_number=version_number,
        original_filename=original_filename,
    )

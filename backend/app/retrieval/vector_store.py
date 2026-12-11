"""ChromaDB persistent vector storage and metadata filtering operations."""

import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection

logger = logging.getLogger(__name__)


def get_persistent_client(chroma_dir: Path) -> chromadb.PersistentClient:
    """Create or open a local ChromaDB PersistentClient."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def init_vector_collection(
    client: Any,
    collection_name: str,
    *,
    embedding_model: str,
    embedding_dimension: int = 384,
) -> Collection:
    """Get or create the cosine-distance ChromaDB collection and verify compatibility."""
    collection = client.get_or_create_collection(
        name=collection_name,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={
            "embedding_model": embedding_model,
            "embedding_dimension": embedding_dimension,
        },
        embedding_function=None,
    )

    stored_meta = collection.metadata or {}
    stored_model = stored_meta.get("embedding_model")
    stored_dim = stored_meta.get("embedding_dimension")

    if stored_model is not None and stored_model != embedding_model:
        raise RuntimeError(
            f"Incompatible embedding model for collection '{collection_name}': "
            f"collection uses '{stored_model}', but '{embedding_model}' is configured. "
            "Reindexing is required."
        )
    if stored_dim is not None and int(stored_dim) != embedding_dimension:
        raise RuntimeError(
            f"Incompatible embedding dimension for collection '{collection_name}': "
            f"collection expects {stored_dim}, but configured model produces {embedding_dimension}. "
            "Reindexing is required."
        )

    return collection


def format_chunk_source_location(chunk: dict[str, Any]) -> str:
    """Build a human-readable source location string from chunk metadata."""
    file_type = str(chunk.get("file_type", "")).lower()
    if file_type == "pdf" and chunk.get("page_number") is not None:
        return f"page {chunk['page_number']}"
    if file_type == "txt" and chunk.get("line_start") is not None:
        start = chunk["line_start"]
        end = chunk.get("line_end") or start
        return f"line {start}" if start == end else f"lines {start}-{end}"
    if file_type == "docx":
        parts: list[str] = []
        if chunk.get("paragraph_start") is not None:
            p_start = chunk["paragraph_start"]
            p_end = chunk.get("paragraph_end") or p_start
            parts.append(
                f"paragraph {p_start}" if p_start == p_end else f"paragraphs {p_start}-{p_end}"
            )
        tables = chunk.get("table_indices") or []
        if tables:
            joined_tables = ", ".join(str(t) for t in tables)
            parts.append(f"table(s) {joined_tables}")
        if parts:
            return ", ".join(parts)
    return str(chunk.get("source_location") or "document body")


def build_chroma_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert a processed chunk dict into ChromaDB-compatible scalar metadata."""
    meta: dict[str, str | int | float | bool] = {
        "chunk_id": str(chunk["chunk_id"]),
        "document_id": str(chunk["document_id"]),
        "version_id": str(chunk["version_id"]),
        "version_number": int(chunk["version_number"]),
        "original_filename": str(chunk["original_filename"]),
        "file_type": str(chunk["file_type"]),
        "chunk_index": int(chunk["chunk_index"]),
        "token_count": int(chunk["token_count"]),
        "source_location": format_chunk_source_location(chunk),
    }

    for optional_int_key in (
        "page_number",
        "line_start",
        "line_end",
        "paragraph_start",
        "paragraph_end",
    ):
        value = chunk.get(optional_int_key)
        if value is not None:
            meta[optional_int_key] = int(value)

    table_indices = chunk.get("table_indices")
    if isinstance(table_indices, list) and table_indices:
        meta["table_indices"] = ",".join(str(int(t)) for t in table_indices)

    effective_from = chunk.get("effective_from")
    if effective_from:
        meta["effective_from"] = str(effective_from)

    return meta


def upsert_chunks(
    collection: Any,
    *,
    ids: list[str],
    embeddings: list[list[float]],
    documents: list[str],
    metadatas: list[dict[str, str | int | float | bool]],
) -> None:
    """Add or update chunk vectors and metadata in ChromaDB."""
    if not ids:
        raise ValueError("Cannot upsert an empty chunk batch.")
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )


def get_chunks_by_ids(collection: Any, chunk_ids: list[str]) -> dict[str, Any]:
    """Retrieve stored chunk records by ID from ChromaDB."""
    if not chunk_ids:
        return {"ids": [], "documents": [], "metadatas": []}
    return collection.get(ids=chunk_ids, include=["documents", "metadatas"])


def check_chunks_exist(collection: Any, chunk_ids: list[str]) -> bool:
    """Return True if all expected chunk IDs exist in the ChromaDB collection."""
    if not chunk_ids:
        return False
    result = collection.get(ids=chunk_ids, include=[])
    found_ids = set(result.get("ids") or [])
    return set(chunk_ids).issubset(found_ids)


def count_chunks(collection: Any) -> int:
    """Return total vector count stored in the ChromaDB collection."""
    return int(collection.count())


def delete_chunks_by_version(collection: Any, version_id: str) -> None:
    """Remove all stored vectors belonging to a specific version ID (recovery cleanup)."""
    collection.delete(where={"version_id": version_id})


def _build_where_filter(
    *,
    version_ids: list[str] | None = None,
    document_ids: list[str] | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB metadata filter applied before similarity search."""
    clauses: list[dict[str, Any]] = []
    if version_ids:
        clauses.append({"version_id": {"$in": version_ids}})
    if document_ids:
        clauses.append({"document_id": {"$in": document_ids}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def search_chunks(
    collection: Any,
    *,
    query_embedding: list[float],
    top_k: int,
    version_ids: list[str] | None = None,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Query ChromaDB for top-K chunks matching optional version/document filters."""
    total_count = count_chunks(collection)
    if total_count == 0 or top_k <= 0:
        return []

    where_filter = _build_where_filter(
        version_ids=version_ids,
        document_ids=document_ids,
    )
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, total_count),
        "include": ["documents", "metadatas", "distances"],
    }
    if where_filter is not None:
        query_kwargs["where"] = where_filter

    raw = collection.query(**query_kwargs)
    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    results: list[dict[str, Any]] = []
    for chunk_id, text, meta, distance in zip(ids, docs, metas, distances):
        results.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": meta or {},
                "cosine_distance": float(distance),
            }
        )
    return results

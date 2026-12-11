"""Integration tests against real temporary ChromaDB persistent collections."""

from pathlib import Path

import pytest

from backend.app.retrieval.vector_store import (
    build_chroma_metadata,
    check_chunks_exist,
    count_chunks,
    delete_chunks_by_version,
    get_chunks_by_ids,
    get_persistent_client,
    init_vector_collection,
    search_chunks,
    upsert_chunks,
)


def _unit_vec(index: int, dim: int = 384) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def test_persistent_collection_upsert_metadata_and_restart(tmp_path: Path) -> None:
    """Real ChromaDB collection persists chunks, metadata, and counts across restarts."""
    chroma_dir = tmp_path / "chroma"
    client1 = get_persistent_client(chroma_dir)
    col1 = init_vector_collection(
        client1,
        "knowledge_chunks",
        embedding_model="all-MiniLM-L6-v2",
        embedding_dimension=384,
    )

    assert count_chunks(col1) == 0
    assert search_chunks(col1, query_embedding=_unit_vec(0), top_k=5) == []

    chunk_pdf = {
        "chunk_id": "v1-0001",
        "document_id": "doc-1",
        "version_id": "v1",
        "version_number": 1,
        "original_filename": "policy.pdf",
        "file_type": "pdf",
        "chunk_index": 1,
        "token_count": 12,
        "page_number": 2,
        "text": "24 paid leaves annually.",
    }
    chunk_docx = {
        "chunk_id": "v2-0001",
        "document_id": "doc-2",
        "version_id": "v2",
        "version_number": 1,
        "original_filename": "handbook.docx",
        "file_type": "docx",
        "chunk_index": 1,
        "token_count": 10,
        "paragraph_start": 1,
        "paragraph_end": 3,
        "table_indices": [1],
        "text": "Manager approves leave requests.",
    }

    upsert_chunks(
        col1,
        ids=["v1-0001", "v2-0001"],
        embeddings=[_unit_vec(0), _unit_vec(1)],
        documents=[chunk_pdf["text"], chunk_docx["text"]],
        metadatas=[build_chroma_metadata(chunk_pdf), build_chroma_metadata(chunk_docx)],
    )

    # Duplicate upsert must not increase total vector count
    upsert_chunks(
        col1,
        ids=["v1-0001"],
        embeddings=[_unit_vec(0)],
        documents=[chunk_pdf["text"]],
        metadatas=[build_chroma_metadata(chunk_pdf)],
    )

    assert count_chunks(col1) == 2
    assert check_chunks_exist(col1, ["v1-0001", "v2-0001"]) is True
    assert check_chunks_exist(col1, ["v1-0001", "missing"]) is False

    fetched = get_chunks_by_ids(col1, ["v1-0001"])
    assert fetched["metadatas"][0]["page_number"] == 2
    assert "line_start" not in fetched["metadatas"][0]

    # Reopen client from disk to verify persistence across restarts
    del col1, client1
    client2 = get_persistent_client(chroma_dir)
    col2 = init_vector_collection(
        client2,
        "knowledge_chunks",
        embedding_model="all-MiniLM-L6-v2",
        embedding_dimension=384,
    )
    assert count_chunks(col2) == 2


def test_similarity_ordering_filtering_and_cleanup(tmp_path: Path) -> None:
    """ChromaDB filters by document_id and version_id before returning ranked matches."""
    client = get_persistent_client(tmp_path / "chroma")
    col = init_vector_collection(
        client,
        "knowledge_chunks",
        embedding_model="all-MiniLM-L6-v2",
        embedding_dimension=384,
    )

    items = [
        ("v1-0001", "doc-1", "v1", "Leave policy text", _unit_vec(0)),
        ("v2-0001", "doc-2", "v2", "Approval rules text", _unit_vec(1)),
        ("v3-0001", "doc-1", "v3", "Unrelated topic", _unit_vec(2)),
    ]
    upsert_chunks(
        col,
        ids=[i[0] for i in items],
        embeddings=[i[4] for i in items],
        documents=[i[3] for i in items],
        metadatas=[
            {
                "chunk_id": cid,
                "document_id": did,
                "version_id": vid,
                "version_number": 1,
                "original_filename": f"{did}.txt",
                "file_type": "txt",
                "chunk_index": 1,
                "token_count": 5,
                "source_location": "line 1",
                "line_start": 1,
                "line_end": 1,
            }
            for cid, did, vid, _txt, _vec in items
        ],
    )

    ranked = search_chunks(col, query_embedding=_unit_vec(0), top_k=3)
    assert [r["chunk_id"] for r in ranked[:1]] == ["v1-0001"]
    assert ranked[0]["cosine_distance"] == pytest.approx(0.0, abs=1e-5)

    doc2_only = search_chunks(
        col,
        query_embedding=_unit_vec(0),
        top_k=5,
        document_ids=["doc-2"],
    )
    assert [r["metadata"]["document_id"] for r in doc2_only] == ["doc-2"]

    v3_only = search_chunks(
        col,
        query_embedding=_unit_vec(0),
        top_k=5,
        version_ids=["v3"],
    )
    assert [r["metadata"]["version_id"] for r in v3_only] == ["v3"]

    delete_chunks_by_version(col, "v3")
    assert count_chunks(col) == 2


def test_incompatible_embedding_configuration_detected(tmp_path: Path) -> None:
    """Opening an existing collection with a different embedding model raises RuntimeError."""
    chroma_dir = tmp_path / "chroma_mismatch"
    client = get_persistent_client(chroma_dir)
    init_vector_collection(
        client,
        "knowledge_chunks",
        embedding_model="all-MiniLM-L6-v2",
        embedding_dimension=384,
    )

    with pytest.raises(RuntimeError, match="Incompatible embedding model"):
        init_vector_collection(
            client,
            "knowledge_chunks",
            embedding_model="other-model",
            embedding_dimension=384,
        )

    with pytest.raises(RuntimeError, match="Incompatible embedding dimension"):
        init_vector_collection(
            client,
            "knowledge_chunks",
            embedding_model="all-MiniLM-L6-v2",
            embedding_dimension=768,
        )

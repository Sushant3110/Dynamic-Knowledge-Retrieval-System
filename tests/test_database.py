"""Tests for SQLite database connectivity and foundational helpers."""

from pathlib import Path
import sqlite3

import pytest

from backend.app.database import (
    check_database_connection,
    get_connection,
    init_database,
    save_document_and_version,
)


def test_database_file_and_parent_directory_creation(tmp_path: Path) -> None:
    """init_database must create nested parent directories and the DB file."""
    db_path = tmp_path / "nested" / "subdir" / "test_metadata.db"
    assert not db_path.parent.exists()

    init_database(db_path)

    assert db_path.parent.exists()
    assert db_path.exists()


def test_database_connectivity_check(tmp_path: Path) -> None:
    """check_database_connection returns True for a valid SQLite database."""
    db_path = tmp_path / "health.db"
    init_database(db_path)

    assert check_database_connection(db_path) is True


def test_foreign_key_enforcement_enabled(tmp_path: Path) -> None:
    """PRAGMA foreign_keys must be enabled on every opened connection."""
    db_path = tmp_path / "fk.db"

    with get_connection(db_path) as conn:
        fk_status = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_status == 1

        conn.execute("CREATE TABLE parents (id INTEGER PRIMARY KEY);")
        conn.execute(
            "CREATE TABLE children ("
            "id INTEGER PRIMARY KEY, "
            "parent_id INTEGER NOT NULL, "
            "FOREIGN KEY (parent_id) REFERENCES parents(id)"
            ");"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO children (parent_id) VALUES (?);", (999,))


def test_database_persistence_across_connections(tmp_path: Path) -> None:
    """Committed writes must persist after closing and reopening connections."""
    db_path = tmp_path / "persist.db"

    with get_connection(db_path) as conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL);")
        conn.execute("INSERT INTO items (name) VALUES (?);", ("policy-2026",))

    with get_connection(db_path) as conn:
        row = conn.execute("SELECT name FROM items WHERE id = ?;", (1,)).fetchone()
        assert row is not None
        assert row["name"] == "policy-2026"


def test_invalid_database_path_handled_gracefully(tmp_path: Path) -> None:
    """Passing a directory as a database file path must fail cleanly."""
    directory_path = tmp_path / "already_a_directory"
    directory_path.mkdir()

    assert check_database_connection(directory_path) is False


def test_phase1_schema_idempotent_and_preserves_existing_data(tmp_path: Path) -> None:
    """Re-running init_database must preserve existing document and version rows."""
    db_path = tmp_path / "phase1_schema.db"
    init_database(db_path)

    save_document_and_version(
        db_path,
        document_id="doc-1",
        title="leave_policy",
        created_at="2026-01-01T00:00:00+00:00",
        version_id="ver-1",
        version_number=1,
        original_filename="leave_policy.txt",
        file_type="txt",
        file_size=42,
        content_hash="abc123",
        stored_file_path=str(tmp_path / "ver-1.txt"),
        processed_file_path=str(tmp_path / "ver-1.json"),
        uploaded_at="2026-01-01T00:00:00+00:00",
        processing_status="processed",
        chunk_count=1,
    )

    init_database(db_path)

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT document_id, version_id FROM document_versions WHERE document_id = ?;",
            ("doc-1",),
        ).fetchone()
        assert row is not None
        assert row["version_id"] == "ver-1"


def test_phase2_migration_preserves_existing_phase1_rows(tmp_path: Path) -> None:
    """init_database migrates Phase 1 tables non-destructively with Phase 2 columns."""
    db_path = tmp_path / "migrate_p1_to_p2.db"
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE document_versions (
                version_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                version_number INTEGER NOT NULL,
                original_filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                stored_file_path TEXT NOT NULL,
                processed_file_path TEXT,
                uploaded_at TEXT NOT NULL,
                processing_status TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                error_message TEXT,
                FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE,
                UNIQUE (document_id, version_number)
            );
            """
        )
        conn.execute(
            "INSERT INTO documents VALUES ('d1', 'policy', '2026-01-01T00:00:00Z');"
        )
        conn.execute(
            "INSERT INTO document_versions VALUES ('v1', 'd1', 1, 'policy.txt', 'txt', 10, 'h1', 'u', 'p', '2026-01-01T00:00:00Z', 'processed', 1, NULL);"
        )

    init_database(db_path)
    init_database(db_path)

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT version_id, index_status, indexed_chunk_count FROM document_versions WHERE version_id = ?;",
            ("v1",),
        ).fetchone()
        assert row is not None
        assert row["index_status"] == "pending"
        assert row["indexed_chunk_count"] == 0


def test_phase3_migration_infers_effective_date_and_drops_global_hash_unique(
    tmp_path: Path,
) -> None:
    """Phase 3 migration preserves data, infers effective_from, and allows A->B->A hashes."""
    db_path = tmp_path / "migrate_p2_to_p3.db"
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE document_versions (
                version_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                version_number INTEGER NOT NULL,
                original_filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                stored_file_path TEXT NOT NULL,
                processed_file_path TEXT,
                uploaded_at TEXT NOT NULL,
                processing_status TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                error_message TEXT,
                index_status TEXT NOT NULL DEFAULT 'pending',
                indexed_at TEXT,
                indexed_chunk_count INTEGER NOT NULL DEFAULT 0,
                indexing_error TEXT,
                FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE,
                UNIQUE (document_id, version_number)
            );
            """
        )
        conn.execute(
            "CREATE UNIQUE INDEX idx_unique_processed_content_hash ON document_versions(content_hash) WHERE processing_status = 'processed';"
        )
        conn.execute(
            "INSERT INTO documents VALUES ('d1', 'policy', '2026-01-01T00:00:00Z');"
        )
        conn.execute(
            "INSERT INTO document_versions VALUES ('v1', 'd1', 1, 'policy.txt', 'txt', 10, 'hash-a', 'u1', 'p1', '2026-03-15T10:00:00Z', 'processed', 1, NULL, 'indexed', '2026-03-15T10:01:00Z', 1, NULL);"
        )

    init_database(db_path)

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT effective_from, effective_date_inferred, publication_status FROM document_versions WHERE version_id = 'v1';"
        ).fetchone()
        assert row["effective_from"] == "2026-03-15"
        assert row["effective_date_inferred"] == 1
        assert row["publication_status"] == "pending"

        # Global hash uniqueness is removed so historical hash reuse (v3 with 'hash-a') succeeds
        conn.execute(
            "INSERT INTO document_versions (version_id, document_id, version_number, original_filename, file_type, file_size, content_hash, stored_file_path, processed_file_path, uploaded_at, effective_from, processing_status, chunk_count) "
            "VALUES ('v3', 'd1', 3, 'policy_v3.txt', 'txt', 10, 'hash-a', 'u3', 'p3', '2026-05-01T10:00:00Z', '2026-05-01', 'processed', 1);"
        )

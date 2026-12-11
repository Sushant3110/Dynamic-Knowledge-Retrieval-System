"""SQLite database connectivity, schema migration, and version metadata helpers.

Data model relationship:
- One logical document (`documents`) can have multiple document versions
  (`document_versions`).
- Each version maintains separate statuses for text processing
  (`processing_status`), vector indexing (`index_status`), and publication
  (`publication_status`), plus an ISO `effective_from` date (`YYYY-MM-DD`).
- SQLite is the single source of truth for version eligibility and
  synchronisation status (`sync_logs`).
- ChromaDB stores text chunks, embeddings, and version identifiers.
"""

from contextlib import contextmanager
import logging
from pathlib import Path
import sqlite3
from typing import Any, Iterator

logger = logging.getLogger(__name__)

_PHASE2_VERSION_COLUMNS: list[tuple[str, str]] = [
    ("index_status", "TEXT NOT NULL DEFAULT 'pending'"),
    ("indexed_at", "TEXT"),
    ("indexed_chunk_count", "INTEGER NOT NULL DEFAULT 0"),
    ("indexing_error", "TEXT"),
]

_PHASE3_DOCUMENT_COLUMNS: list[tuple[str, str]] = [
    ("updated_at", "TEXT"),
    ("monitored_file_path", "TEXT"),
]

_PHASE3_VERSION_COLUMNS: list[tuple[str, str]] = [
    ("effective_from", "TEXT"),
    ("effective_date_inferred", "INTEGER NOT NULL DEFAULT 0"),
    ("published_at", "TEXT"),
    ("publication_status", "TEXT NOT NULL DEFAULT 'pending'"),
    ("update_source", "TEXT NOT NULL DEFAULT 'upload'"),
]

_VERSION_SELECT_FIELDS = """
    version_id,
    document_id,
    version_number,
    original_filename,
    file_type,
    file_size,
    content_hash,
    stored_file_path,
    processed_file_path,
    uploaded_at,
    effective_from,
    effective_date_inferred,
    published_at,
    processing_status,
    index_status,
    publication_status,
    update_source,
    chunk_count,
    indexed_chunk_count,
    indexed_at,
    error_message,
    indexing_error
"""


@contextmanager
def get_connection(database_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a per-operation SQLite connection with foreign keys enabled.

    Creates parent directories if needed and always closes the connection.
    """
    conn: sqlite3.Connection | None = None
    try:
        database_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(database_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except sqlite3.Error:
        if conn is not None:
            conn.rollback()
        raise
    finally:
        if conn is not None:
            conn.close()


def _migrate_missing_columns(
    conn: sqlite3.Connection,
    table_name: str,
    columns: list[tuple[str, str]],
) -> None:
    """Idempotently add missing columns to an existing SQLite table."""
    existing_cols = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    }
    for col_name, col_def in columns:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def};")


def init_database(database_path: Path) -> None:
    """Initialise SQLite and idempotently create/migrate Phase 1–3 tables."""
    with get_connection(database_path) as conn:
        conn.execute("SELECT 1;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                document_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT,
                monitored_file_path TEXT
            );
            """
        )
        _migrate_missing_columns(conn, "documents", _PHASE3_DOCUMENT_COLUMNS)
        conn.execute(
            """
            UPDATE documents
            SET updated_at = created_at
            WHERE updated_at IS NULL;
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS document_versions (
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
                effective_from TEXT,
                effective_date_inferred INTEGER NOT NULL DEFAULT 0,
                published_at TEXT,
                processing_status TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                error_message TEXT,
                index_status TEXT NOT NULL DEFAULT 'pending',
                indexed_at TEXT,
                indexed_chunk_count INTEGER NOT NULL DEFAULT 0,
                indexing_error TEXT,
                publication_status TEXT NOT NULL DEFAULT 'pending',
                update_source TEXT NOT NULL DEFAULT 'upload',
                FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE,
                UNIQUE (document_id, version_number)
            );
            """
        )
        _migrate_missing_columns(conn, "document_versions", _PHASE2_VERSION_COLUMNS)
        _migrate_missing_columns(conn, "document_versions", _PHASE3_VERSION_COLUMNS)

        # Remove Phase 1 global unique content_hash index so historical revisions (A -> B -> A)
        # can reuse historical content under a new effective date.
        conn.execute("DROP INDEX IF EXISTS idx_unique_processed_content_hash;")

        # Backfill inferred effective dates for legacy rows that lacked effective_from.
        conn.execute(
            """
            UPDATE document_versions
            SET effective_from = substr(uploaded_at, 1, 10),
                effective_date_inferred = 1
            WHERE effective_from IS NULL
              AND processing_status = 'processed'
              AND length(uploaded_at) >= 10;
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sync_logs (
                sync_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                registered_file TEXT NOT NULL,
                checked_at TEXT NOT NULL,
                sync_status TEXT NOT NULL,
                detected_hash TEXT,
                created_version_id TEXT,
                error_message TEXT,
                FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
            );
            """
        )

        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_documents_monitored_path
            ON documents(monitored_file_path)
            WHERE monitored_file_path IS NOT NULL;
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_document_versions_document_id
            ON document_versions(document_id);
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_document_versions_content_hash
            ON document_versions(content_hash);
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_document_versions_index_status
            ON document_versions(index_status);
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_document_versions_effective_from
            ON document_versions(document_id, effective_from);
            """
        )
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_published_effective_date
            ON document_versions(document_id, effective_from)
            WHERE publication_status = 'published' AND effective_from IS NOT NULL;
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_sync_logs_document_checked
            ON sync_logs(document_id, checked_at DESC);
            """
        )
    logger.info("SQLite database initialised at %s", database_path)


def check_database_connection(database_path: Path) -> bool:
    """Return True if SQLite responds to a simple connectivity query."""
    try:
        with get_connection(database_path) as conn:
            cursor = conn.execute("SELECT 1;")
            row = cursor.fetchone()
            return row is not None and row[0] == 1
    except (sqlite3.Error, OSError) as exc:
        logger.error("SQLite connectivity check failed: %s", exc)
        return False


def get_processed_version_by_hash(
    database_path: Path, content_hash: str
) -> dict[str, Any] | None:
    """Return an existing successfully processed version with matching SHA-256 hash."""
    with get_connection(database_path) as conn:
        row = conn.execute(
            f"""
            SELECT {_VERSION_SELECT_FIELDS}
            FROM document_versions
            WHERE content_hash = ?
              AND processing_status = 'processed'
            ORDER BY uploaded_at DESC, version_number DESC
            LIMIT 1;
            """,
            (content_hash,),
        ).fetchone()
        return dict(row) if row is not None else None


def save_document_and_version(
    database_path: Path,
    *,
    document_id: str,
    title: str,
    created_at: str,
    version_id: str,
    version_number: int,
    original_filename: str,
    file_type: str,
    file_size: int,
    content_hash: str,
    stored_file_path: str,
    processed_file_path: str | None,
    uploaded_at: str,
    processing_status: str,
    chunk_count: int,
    error_message: str | None = None,
    index_status: str = "pending",
    effective_from: str | None = None,
    effective_date_inferred: bool = False,
    publication_status: str = "pending",
    published_at: str | None = None,
    update_source: str = "upload",
    monitored_file_path: str | None = None,
) -> None:
    """Insert a logical document and its initial version in one transaction."""
    with get_connection(database_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                document_id, title, created_at, updated_at, monitored_file_path
            )
            VALUES (?, ?, ?, ?, ?);
            """,
            (document_id, title, created_at, created_at, monitored_file_path),
        )
        conn.execute(
            """
            INSERT INTO document_versions (
                version_id,
                document_id,
                version_number,
                original_filename,
                file_type,
                file_size,
                content_hash,
                stored_file_path,
                processed_file_path,
                uploaded_at,
                effective_from,
                effective_date_inferred,
                published_at,
                processing_status,
                chunk_count,
                error_message,
                index_status,
                publication_status,
                update_source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                version_id,
                document_id,
                version_number,
                original_filename,
                file_type,
                file_size,
                content_hash,
                stored_file_path,
                processed_file_path,
                uploaded_at,
                effective_from,
                1 if effective_date_inferred else 0,
                published_at,
                processing_status,
                chunk_count,
                error_message,
                index_status,
                publication_status,
                update_source,
            ),
        )


def get_next_version_number(database_path: Path, document_id: str) -> int:
    """Return the next sequential version number for a logical document."""
    with get_connection(database_path) as conn:
        row = conn.execute(
            """
            SELECT COALESCE(MAX(version_number), 0) AS max_ver
            FROM document_versions
            WHERE document_id = ?;
            """,
            (document_id,),
        ).fetchone()
        return int(row["max_ver"]) + 1 if row is not None else 1


def create_pending_version(
    database_path: Path,
    *,
    version_id: str,
    document_id: str,
    version_number: int,
    original_filename: str,
    file_type: str,
    file_size: int,
    content_hash: str,
    stored_file_path: str,
    uploaded_at: str,
    effective_from: str,
    effective_date_inferred: bool = False,
    update_source: str = "upload",
) -> None:
    """Create a pending document_versions row before processing and indexing."""
    with get_connection(database_path) as conn:
        conn.execute(
            """
            INSERT INTO document_versions (
                version_id,
                document_id,
                version_number,
                original_filename,
                file_type,
                file_size,
                content_hash,
                stored_file_path,
                processed_file_path,
                uploaded_at,
                effective_from,
                effective_date_inferred,
                published_at,
                processing_status,
                chunk_count,
                error_message,
                index_status,
                publication_status,
                update_source
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, NULL, 'pending', 0, NULL, 'pending', 'pending', ?);
            """,
            (
                version_id,
                document_id,
                version_number,
                original_filename,
                file_type,
                file_size,
                content_hash,
                stored_file_path,
                uploaded_at,
                effective_from,
                1 if effective_date_inferred else 0,
                update_source,
            ),
        )


def update_version_processing(
    database_path: Path,
    version_id: str,
    *,
    processing_status: str,
    processed_file_path: str | None = None,
    chunk_count: int = 0,
    error_message: str | None = None,
    publication_status: str | None = None,
) -> None:
    """Update text extraction and chunking status for a version."""
    with get_connection(database_path) as conn:
        if publication_status is not None:
            conn.execute(
                """
                UPDATE document_versions
                SET processing_status = ?,
                    processed_file_path = ?,
                    chunk_count = ?,
                    error_message = ?,
                    publication_status = ?
                WHERE version_id = ?;
                """,
                (
                    processing_status,
                    processed_file_path,
                    chunk_count,
                    error_message,
                    publication_status,
                    version_id,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE document_versions
                SET processing_status = ?,
                    processed_file_path = ?,
                    chunk_count = ?,
                    error_message = ?
                WHERE version_id = ?;
                """,
                (
                    processing_status,
                    processed_file_path,
                    chunk_count,
                    error_message,
                    version_id,
                ),
            )


def update_version_index_status(
    database_path: Path,
    version_id: str,
    *,
    index_status: str,
    indexed_at: str | None = None,
    indexed_chunk_count: int = 0,
    indexing_error: str | None = None,
) -> None:
    """Update vector indexing status metadata for a document version."""
    with get_connection(database_path) as conn:
        conn.execute(
            """
            UPDATE document_versions
            SET index_status = ?,
                indexed_at = ?,
                indexed_chunk_count = ?,
                indexing_error = ?
            WHERE version_id = ?;
            """,
            (
                index_status,
                indexed_at,
                indexed_chunk_count,
                indexing_error,
                version_id,
            ),
        )


def publish_version_in_db(
    database_path: Path,
    *,
    document_id: str,
    version_id: str,
    published_at: str,
) -> None:
    """Atomically mark a verified, indexed version as published in SQLite."""
    with get_connection(database_path) as conn:
        conn.execute(
            """
            UPDATE document_versions
            SET publication_status = 'published',
                published_at = ?
            WHERE version_id = ?
              AND document_id = ?
              AND processing_status = 'processed'
              AND index_status = 'indexed';
            """,
            (published_at, version_id, document_id),
        )
        conn.execute(
            """
            UPDATE documents
            SET updated_at = ?
            WHERE document_id = ?;
            """,
            (published_at, document_id),
        )


def mark_version_publication_failed(
    database_path: Path,
    version_id: str,
    *,
    error_message: str | None = None,
) -> None:
    """Mark a version's publication_status as failed without affecting older versions."""
    with get_connection(database_path) as conn:
        conn.execute(
            """
            UPDATE document_versions
            SET publication_status = 'failed',
                error_message = COALESCE(error_message, ?)
            WHERE version_id = ?;
            """,
            (error_message, version_id),
        )


def has_published_effective_date(
    database_path: Path,
    document_id: str,
    effective_from: str,
    *,
    exclude_version_id: str | None = None,
) -> bool:
    """Return True if a published version already occupies effective_from for document_id."""
    with get_connection(database_path) as conn:
        if exclude_version_id:
            row = conn.execute(
                """
                SELECT 1
                FROM document_versions
                WHERE document_id = ?
                  AND effective_from = ?
                  AND publication_status = 'published'
                  AND version_id != ?
                LIMIT 1;
                """,
                (document_id, effective_from, exclude_version_id),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT 1
                FROM document_versions
                WHERE document_id = ?
                  AND effective_from = ?
                  AND publication_status = 'published'
                LIMIT 1;
                """,
                (document_id, effective_from),
            ).fetchone()
        return row is not None


def get_document_by_id(database_path: Path, document_id: str) -> dict[str, Any] | None:
    """Return logical document metadata from documents table, or None."""
    with get_connection(database_path) as conn:
        row = conn.execute(
            """
            SELECT document_id, title, created_at, updated_at, monitored_file_path
            FROM documents
            WHERE document_id = ?;
            """,
            (document_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def get_document_by_monitored_path(
    database_path: Path, monitored_file_path: str
) -> dict[str, Any] | None:
    """Return the logical document registered for a monitored relative path, if any."""
    with get_connection(database_path) as conn:
        row = conn.execute(
            """
            SELECT document_id, title, created_at, updated_at, monitored_file_path
            FROM documents
            WHERE monitored_file_path = ?;
            """,
            (monitored_file_path,),
        ).fetchone()
        return dict(row) if row is not None else None


def set_document_monitored_path(
    database_path: Path, document_id: str, monitored_file_path: str, updated_at: str
) -> None:
    """Associate a relative monitored file path with a logical document."""
    with get_connection(database_path) as conn:
        conn.execute(
            """
            UPDATE documents
            SET monitored_file_path = ?,
                updated_at = ?
            WHERE document_id = ?;
            """,
            (monitored_file_path, updated_at, document_id),
        )


def list_monitored_documents(database_path: Path) -> list[dict[str, Any]]:
    """Return all logical documents that have a registered monitored file path."""
    with get_connection(database_path) as conn:
        rows = conn.execute(
            """
            SELECT document_id, title, created_at, updated_at, monitored_file_path
            FROM documents
            WHERE monitored_file_path IS NOT NULL
            ORDER BY created_at ASC, document_id ASC;
            """
        ).fetchall()
        return [dict(row) for row in rows]


def get_version_by_id(database_path: Path, version_id: str) -> dict[str, Any] | None:
    """Return a single document_versions row by version_id, or None."""
    with get_connection(database_path) as conn:
        row = conn.execute(
            f"""
            SELECT {_VERSION_SELECT_FIELDS}
            FROM document_versions
            WHERE version_id = ?;
            """,
            (version_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def get_document_version(
    database_path: Path, document_id: str, version_id: str
) -> dict[str, Any] | None:
    """Return a specific version verifying that it belongs to document_id."""
    with get_connection(database_path) as conn:
        row = conn.execute(
            f"""
            SELECT {_VERSION_SELECT_FIELDS}
            FROM document_versions
            WHERE document_id = ? AND version_id = ?;
            """,
            (document_id, version_id),
        ).fetchone()
        return dict(row) if row is not None else None


def get_versions_for_document(
    database_path: Path, document_id: str
) -> list[dict[str, Any]]:
    """Return all versions belonging to a document ordered by version_number ASC."""
    with get_connection(database_path) as conn:
        rows = conn.execute(
            f"""
            SELECT {_VERSION_SELECT_FIELDS}
            FROM document_versions
            WHERE document_id = ?
            ORDER BY version_number ASC;
            """,
            (document_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def get_latest_uploaded_version(
    database_path: Path, document_id: str
) -> dict[str, Any] | None:
    """Return the most recently uploaded version for a logical document."""
    with get_connection(database_path) as conn:
        row = conn.execute(
            f"""
            SELECT {_VERSION_SELECT_FIELDS}
            FROM document_versions
            WHERE document_id = ?
            ORDER BY version_number DESC
            LIMIT 1;
            """,
            (document_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def get_applicable_version_for_document(
    database_path: Path, document_id: str, as_of_date: str
) -> dict[str, Any] | None:
    """Return the published & indexed version with greatest effective_from <= as_of_date."""
    with get_connection(database_path) as conn:
        row = conn.execute(
            f"""
            SELECT {_VERSION_SELECT_FIELDS}
            FROM document_versions
            WHERE document_id = ?
              AND processing_status = 'processed'
              AND index_status = 'indexed'
              AND publication_status = 'published'
              AND effective_from IS NOT NULL
              AND effective_from <= ?
            ORDER BY effective_from DESC, version_number DESC
            LIMIT 1;
            """,
            (document_id, as_of_date),
        ).fetchone()
        return dict(row) if row is not None else None


def get_applicable_versions(
    database_path: Path,
    as_of_date: str,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return the applicable published & indexed version per document for as_of_date."""
    with get_connection(database_path) as conn:
        if document_ids:
            placeholders = ", ".join("?" for _ in document_ids)
            rows = conn.execute(
                f"""
                SELECT {_VERSION_SELECT_FIELDS}
                FROM document_versions
                WHERE processing_status = 'processed'
                  AND index_status = 'indexed'
                  AND publication_status = 'published'
                  AND effective_from IS NOT NULL
                  AND effective_from <= ?
                  AND document_id IN ({placeholders})
                ORDER BY effective_from DESC, version_number DESC;
                """,
                (as_of_date, *document_ids),
            ).fetchall()
        else:
            rows = conn.execute(
                f"""
                SELECT {_VERSION_SELECT_FIELDS}
                FROM document_versions
                WHERE processing_status = 'processed'
                  AND index_status = 'indexed'
                  AND publication_status = 'published'
                  AND effective_from IS NOT NULL
                  AND effective_from <= ?
                ORDER BY effective_from DESC, version_number DESC;
                """,
                (as_of_date,),
            ).fetchall()

    selected_by_doc: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = dict(row)
        doc_id = item["document_id"]
        if doc_id not in selected_by_doc:
            selected_by_doc[doc_id] = item
    return list(selected_by_doc.values())


def _filter_newer_versions(
    rows: list[sqlite3.Row],
    current_effective_from: str | None,
    current_version_number: int,
) -> list[dict[str, Any]]:
    """Keep rows whose effective date or version number supersedes the current version."""
    newer: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        eff = item.get("effective_from")
        if current_effective_from is None:
            newer.append(item)
        elif eff is not None and (
            eff > current_effective_from
            or (
                eff == current_effective_from
                and item["version_number"] > current_version_number
            )
        ):
            newer.append(item)
        elif eff is None and item["version_number"] > current_version_number:
            newer.append(item)
    return newer


def get_failed_newer_updates(
    database_path: Path,
    document_id: str,
    as_of_date: str,
    *,
    current_effective_from: str | None = None,
    current_version_number: int = 0,
) -> list[dict[str, Any]]:
    """Return failed update attempts that are newer than or on-or-after the current version."""
    with get_connection(database_path) as conn:
        rows = conn.execute(
            f"""
            SELECT {_VERSION_SELECT_FIELDS}
            FROM document_versions
            WHERE document_id = ?
              AND (publication_status = 'failed' OR index_status = 'failed' OR processing_status = 'failed')
              AND (effective_from IS NULL OR effective_from <= ?)
            ORDER BY version_number DESC;
            """,
            (document_id, as_of_date),
        ).fetchall()

    return _filter_newer_versions(
        rows, current_effective_from, current_version_number
    )


def get_pending_newer_updates(
    database_path: Path,
    document_id: str,
    as_of_date: str,
    *,
    current_effective_from: str | None = None,
    current_version_number: int = 0,
) -> list[dict[str, Any]]:
    """Return pending/in-progress updates applicable on or before as_of_date."""
    with get_connection(database_path) as conn:
        rows = conn.execute(
            f"""
            SELECT {_VERSION_SELECT_FIELDS}
            FROM document_versions
            WHERE document_id = ?
              AND processing_status != 'failed'
              AND index_status != 'failed'
              AND publication_status = 'pending'
              AND (effective_from IS NULL OR effective_from <= ?)
            ORDER BY version_number DESC;
            """,
            (document_id, as_of_date),
        ).fetchall()

    return _filter_newer_versions(
        rows, current_effective_from, current_version_number
    )


def get_document_titles(
    database_path: Path, document_ids: list[str] | None = None
) -> dict[str, str]:
    """Return a mapping of document_id -> logical title."""
    with get_connection(database_path) as conn:
        if document_ids:
            placeholders = ", ".join("?" for _ in document_ids)
            rows = conn.execute(
                f"SELECT document_id, title FROM documents WHERE document_id IN ({placeholders});",
                tuple(document_ids),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT document_id, title FROM documents;"
            ).fetchall()
        return {row["document_id"]: row["title"] for row in rows}


def get_published_versions_up_to(
    database_path: Path,
    max_date: str,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return all published & indexed versions with effective_from <= max_date ordered chronologically."""
    with get_connection(database_path) as conn:
        if document_ids:
            placeholders = ", ".join("?" for _ in document_ids)
            rows = conn.execute(
                f"""
                SELECT {_VERSION_SELECT_FIELDS}
                FROM document_versions
                WHERE processing_status = 'processed'
                  AND index_status = 'indexed'
                  AND publication_status = 'published'
                  AND effective_from IS NOT NULL
                  AND effective_from <= ?
                  AND document_id IN ({placeholders})
                ORDER BY document_id ASC, effective_from ASC, version_number ASC;
                """,
                (max_date, *document_ids),
            ).fetchall()
        else:
            rows = conn.execute(
                f"""
                SELECT {_VERSION_SELECT_FIELDS}
                FROM document_versions
                WHERE processing_status = 'processed'
                  AND index_status = 'indexed'
                  AND publication_status = 'published'
                  AND effective_from IS NOT NULL
                  AND effective_from <= ?
                ORDER BY document_id ASC, effective_from ASC, version_number ASC;
                """,
                (max_date,),
            ).fetchall()
        return [dict(row) for row in rows]


def get_legacy_pending_publications(database_path: Path) -> list[dict[str, Any]]:
    """Return Phase 2 processed+indexed versions still awaiting Phase 3 publication."""
    with get_connection(database_path) as conn:
        rows = conn.execute(
            f"""
            SELECT {_VERSION_SELECT_FIELDS}
            FROM document_versions
            WHERE processing_status = 'processed'
              AND index_status = 'indexed'
              AND publication_status = 'pending'
              AND indexed_at IS NOT NULL
            ORDER BY uploaded_at ASC, version_number ASC;
            """
        ).fetchall()
        return [dict(row) for row in rows]


def get_existing_document_ids(
    database_path: Path, document_ids: list[str]
) -> set[str]:
    """Return the subset of supplied document_ids that exist in SQLite."""
    if not document_ids:
        return set()
    placeholders = ", ".join("?" for _ in document_ids)
    with get_connection(database_path) as conn:
        rows = conn.execute(
            f"SELECT document_id FROM documents WHERE document_id IN ({placeholders});",
            tuple(document_ids),
        ).fetchall()
        return {row["document_id"] for row in rows}


def get_indexed_version_ids(
    database_path: Path,
    document_ids: list[str] | None = None,
    as_of_date: str | None = None,
) -> list[str]:
    """Return version IDs eligible for default retrieval.

    When `as_of_date` is provided (Phase 3 default retrieval), returns only
    the currently applicable published & indexed version per document.
    """
    if as_of_date is not None:
        applicable = get_applicable_versions(
            database_path, as_of_date, document_ids=document_ids
        )
        return [item["version_id"] for item in applicable]

    with get_connection(database_path) as conn:
        if document_ids:
            placeholders = ", ".join("?" for _ in document_ids)
            rows = conn.execute(
                f"""
                SELECT version_id
                FROM document_versions
                WHERE processing_status = 'processed'
                  AND index_status = 'indexed'
                  AND publication_status = 'published'
                  AND document_id IN ({placeholders})
                ORDER BY uploaded_at DESC, version_id ASC;
                """,
                tuple(document_ids),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT version_id
                FROM document_versions
                WHERE processing_status = 'processed'
                  AND index_status = 'indexed'
                  AND publication_status = 'published'
                ORDER BY uploaded_at DESC, version_id ASC;
                """
            ).fetchall()
        return [row["version_id"] for row in rows]


def list_documents(database_path: Path) -> list[dict[str, Any]]:
    """Return all registered documents with their latest version summary and count."""
    with get_connection(database_path) as conn:
        rows = conn.execute(
            """
            SELECT
                d.document_id,
                d.title,
                d.created_at,
                d.updated_at,
                d.monitored_file_path,
                dv.version_id,
                dv.version_number,
                dv.original_filename,
                dv.file_type,
                dv.file_size,
                dv.content_hash,
                dv.effective_from,
                dv.effective_date_inferred,
                dv.published_at,
                dv.processing_status,
                dv.uploaded_at,
                dv.chunk_count,
                dv.error_message,
                dv.index_status,
                dv.indexed_at,
                dv.indexed_chunk_count,
                dv.indexing_error,
                dv.publication_status,
                (
                    SELECT COUNT(*)
                    FROM document_versions dv_cnt
                    WHERE dv_cnt.document_id = d.document_id
                ) AS version_count
            FROM documents d
            JOIN document_versions dv
              ON dv.document_id = d.document_id
            WHERE dv.version_number = (
                SELECT MAX(dv2.version_number)
                FROM document_versions dv2
                WHERE dv2.document_id = d.document_id
            )
            ORDER BY dv.uploaded_at DESC, d.document_id ASC;
            """
        ).fetchall()
        return [dict(row) for row in rows]


def get_document_details(
    database_path: Path, document_id: str
) -> dict[str, Any] | None:
    """Return document metadata, latest sync status, and all versions, or None."""
    with get_connection(database_path) as conn:
        doc_row = conn.execute(
            """
            SELECT document_id, title, created_at, updated_at, monitored_file_path
            FROM documents
            WHERE document_id = ?;
            """,
            (document_id,),
        ).fetchone()
        if doc_row is None:
            return None

        version_rows = conn.execute(
            f"""
            SELECT {_VERSION_SELECT_FIELDS}
            FROM document_versions
            WHERE document_id = ?
            ORDER BY version_number ASC;
            """,
            (document_id,),
        ).fetchall()

        sync_row = conn.execute(
            """
            SELECT sync_status, checked_at
            FROM sync_logs
            WHERE document_id = ?
            ORDER BY checked_at DESC, rowid DESC
            LIMIT 1;
            """,
            (document_id,),
        ).fetchone()

        document = dict(doc_row)
        document["latest_sync_status"] = sync_row["sync_status"] if sync_row else None
        document["latest_sync_checked_at"] = sync_row["checked_at"] if sync_row else None
        document["versions"] = [dict(row) for row in version_rows]
        return document


def get_initial_version_for_document(
    database_path: Path, document_id: str
) -> dict[str, Any] | None:
    """Return the initial version record (version 1) for a document, if present."""
    with get_connection(database_path) as conn:
        row = conn.execute(
            f"""
            SELECT {_VERSION_SELECT_FIELDS}
            FROM document_versions
            WHERE document_id = ?
            ORDER BY version_number ASC
            LIMIT 1;
            """,
            (document_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def insert_sync_log(
    database_path: Path,
    *,
    sync_id: str,
    document_id: str,
    registered_file: str,
    checked_at: str,
    sync_status: str,
    detected_hash: str | None = None,
    created_version_id: str | None = None,
    error_message: str | None = None,
) -> None:
    """Record a monitored-file synchronisation or startup check event."""
    with get_connection(database_path) as conn:
        conn.execute(
            """
            INSERT INTO sync_logs (
                sync_id,
                document_id,
                registered_file,
                checked_at,
                sync_status,
                detected_hash,
                created_version_id,
                error_message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                sync_id,
                document_id,
                registered_file,
                checked_at,
                sync_status,
                detected_hash,
                created_version_id,
                error_message,
            ),
        )


def get_latest_sync_log(database_path: Path, document_id: str) -> dict[str, Any] | None:
    """Return the most recent sync_logs row for a logical document."""
    with get_connection(database_path) as conn:
        row = conn.execute(
            """
            SELECT sync_id, document_id, registered_file, checked_at,
                   sync_status, detected_hash, created_version_id, error_message
            FROM sync_logs
            WHERE document_id = ?
            ORDER BY checked_at DESC, rowid DESC
            LIMIT 1;
            """,
            (document_id,),
        ).fetchone()
        return dict(row) if row is not None else None


def list_latest_sync_statuses(database_path: Path) -> list[dict[str, Any]]:
    """Return latest synchronisation status for every monitored logical document."""
    with get_connection(database_path) as conn:
        rows = conn.execute(
            """
            SELECT
                d.document_id,
                d.title,
                d.monitored_file_path AS registered_file,
                sl.sync_status,
                sl.checked_at,
                sl.detected_hash,
                sl.created_version_id,
                sl.error_message
            FROM documents d
            LEFT JOIN sync_logs sl
              ON sl.sync_id = (
                  SELECT sl2.sync_id
                  FROM sync_logs sl2
                  WHERE sl2.document_id = d.document_id
                  ORDER BY sl2.checked_at DESC, sl2.rowid DESC
                  LIMIT 1
              )
            WHERE d.monitored_file_path IS NOT NULL
            ORDER BY d.created_at ASC, d.document_id ASC;
            """
        ).fetchall()
        return [dict(row) for row in rows]

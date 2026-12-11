"""Seed a synthetic multi-version demonstration dataset using the production pipeline.

Safety requirements:
- Never deletes existing user documents or resets the database.
- Skips already-ingested identical versions cleanly when re-run.
- Requires either explicit `--confirm` (when writing to configured `data/`) or
  `--demo-dir <path>` to target a separate demonstration environment.
"""

import argparse
import hashlib
import io
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import Settings, get_settings  # noqa: E402
from backend.app.database import get_connection, init_database  # noqa: E402
from backend.app.ingestion.pipeline import ingest_stream  # noqa: E402
from backend.app.services.version_manager import create_new_version_from_stream  # noqa: E402

LEAVE_2024_BYTES = (
    b"Employee Leave Policy (2024 Edition)\n"
    b"Effective Date: 2024-01-01\n\n"
    b"1. Annual Paid Leave\n"
    b"Full-time employees receive 18 paid leaves annually.\n"
    b"Employees may carry forward up to 3 unused paid leaves into the following year.\n\n"
    b"2. Paid Sick Leave\n"
    b"Employees receive 8 days of paid sick leave annually.\n"
)

LEAVE_2025_BYTES = (
    b"Employee Leave Policy (2025 Edition)\n"
    b"Effective Date: 2025-01-01\n\n"
    b"1. Annual Paid Leave\n"
    b"Full-time employees receive 21 paid leaves annually.\n"
    b"Employees may carry forward up to 5 unused paid leaves into the following year.\n\n"
    b"2. Paid Sick Leave\n"
    b"Employees receive 10 days of paid sick leave annually.\n"
)

LEAVE_2026_BYTES = (
    b"Employee Leave Policy (2026 Edition)\n"
    b"Effective Date: 2026-01-01\n\n"
    b"1. Annual Paid Leave\n"
    b"Full-time employees receive 24 paid leaves annually.\n"
    b"Employees may carry forward up to 7 unused paid leaves into the following year.\n\n"
    b"2. Paid Sick Leave\n"
    b"Employees receive 12 days of paid sick leave annually.\n"
)


def _find_document_by_version_hash(database_path: Path, content_hash: str) -> str | None:
    if not database_path.is_file():
        return None
    with get_connection(database_path) as conn:
        row = conn.execute(
            """
            SELECT document_id
            FROM document_versions
            WHERE content_hash = ?
              AND processing_status = 'processed'
            ORDER BY uploaded_at ASC
            LIMIT 1;
            """,
            (content_hash,),
        ).fetchone()
        return str(row["document_id"]) if row is not None else None


def seed_demo_knowledge_base(settings: Settings) -> dict[str, object]:
    """Ingest and index the 2024 -> 2025 -> 2026 Employee Leave Policy demo versions."""
    init_database(settings.database_path)
    hash_2024 = hashlib.sha256(LEAVE_2024_BYTES).hexdigest()
    existing_doc_id = _find_document_by_version_hash(settings.database_path, hash_2024)

    created_versions = 0
    skipped_versions = 0

    if existing_doc_id is not None:
        doc_id = existing_doc_id
        skipped_versions += 1
        print(f"2024 baseline already exists under document_id={doc_id}; reusing logical document.")
    else:
        v1 = ingest_stream(
            file_obj=io.BytesIO(LEAVE_2024_BYTES),
            raw_filename="demo_employee_leave_policy_2024.txt",
            settings=settings,
            effective_from="2024-01-01",
        )
        doc_id = str(v1.document_id)
        created_versions += 1
        print(f"Created demo document_id={doc_id} v1 (2024-01-01): {v1.status}/{v1.index_status}")

    for filename, payload_bytes, eff_date in (
        ("demo_employee_leave_policy_2025.txt", LEAVE_2025_BYTES, "2025-01-01"),
        ("demo_employee_leave_policy_2026.txt", LEAVE_2026_BYTES, "2026-01-01"),
    ):
        try:
            res = create_new_version_from_stream(
                document_id=doc_id,
                file_obj=io.BytesIO(payload_bytes),
                raw_filename=filename,
                effective_from=eff_date,
                settings=settings,
            )
            if res.get("status") == "unchanged":
                skipped_versions += 1
                print(f"{filename} ({eff_date}) already exists as unchanged; skipped.")
            else:
                created_versions += 1
                print(
                    f"Added {filename} v{res.get('version_number')} ({eff_date}): "
                    f"publication={res.get('publication_status')}"
                )
        except ValueError as exc:
            skipped_versions += 1
            print(f"Skipped {filename} ({eff_date}): {exc}")

    return {
        "document_id": doc_id,
        "created_versions": created_versions,
        "skipped_versions": skipped_versions,
    }


def _build_settings_for_demo_dir(demo_dir: Path) -> Settings:
    base = get_settings()
    resolved = demo_dir.resolve()
    return Settings(
        _env_file=None,
        app_env="development",
        gemini_api_key=base.get_gemini_api_key(),
        gemini_model=base.gemini_model,
        embedding_model=base.embedding_model,
        embedding_device=base.embedding_device,
        database_path=resolved / "metadata.db",
        upload_dir=resolved / "uploads",
        processed_dir=resolved / "processed",
        monitored_dir=resolved / "monitored",
        chroma_dir=resolved / "chroma",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Seed synthetic 2024/2025/2026 policy demo documents safely."
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Explicitly confirm adding synthetic demo versions to the configured application data directory.",
    )
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=None,
        help="Optional dedicated directory for demo storage instead of configured `data/`.",
    )
    args = parser.parse_args()

    if args.demo_dir is not None:
        settings = _build_settings_for_demo_dir(args.demo_dir)
    elif args.confirm:
        settings = get_settings()
    else:
        print(
            "Refusing to modify persistent application data without confirmation.\n"
            "Pass --confirm to add demo versions to configured `data/`, or pass --demo-dir <path> "
            "to use an isolated demo folder."
        )
        return 1

    seed_demo_knowledge_base(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

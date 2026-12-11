"""Tests for pre-retrieval version filtering, stale regression, and freshness warnings."""

from datetime import date
import io
import math
from pathlib import Path
from unittest.mock import patch

from backend.app.config import Settings
from backend.app.database import insert_sync_log
from backend.app.ingestion.pipeline import ingest_stream
from backend.app.retrieval.rag_pipeline import (
    NO_APPLICABLE_HISTORICAL_MESSAGE,
    run_rag_pipeline,
)
from backend.app.retrieval.retriever import (
    retrieve_relevant_chunks,
    retrieve_version_aware_chunks,
)
from backend.app.retrieval.vector_store import (
    get_persistent_client,
    init_vector_collection,
    search_chunks,
)
from backend.app.services.file_sync import (
    check_monitored_files_startup,
    register_monitored_file,
    sync_monitored_documents,
)
from backend.app.services.version_manager import create_new_version_from_stream

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")
FIXED_TODAY = date(2026, 12, 11)


class _SemanticPriorityEmbedder:
    """Embedder where 2024 text matches leave queries MORE closely than 2026 text."""

    max_seq_length = 256

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        vectors = []
        for text in texts:
            lower = text.lower()
            vec = [0.0] * 384
            if "legacy_exact_match" in lower or "paid leaves" in lower and "2024" in lower:
                vec[0] = 1.0
            elif "paid leaves" in lower:
                vec[0] = 0.75
                vec[1] = 0.66
            else:
                vec[2] = 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            vectors.append([x / norm for x in vec])
        return vectors


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        app_env="testing",
        gemini_api_key="fake-key",
        embedding_model=LOCAL_TOKENIZER,
        database_path=tmp_path / "metadata.db",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        monitored_dir=tmp_path / "monitored",
        chroma_dir=tmp_path / "chroma",
        distance_threshold=1.4,
    )


def test_stale_information_regression_version_filter_beats_similarity(
    tmp_path: Path,
) -> None:
    """Version eligibility applied before Chroma search prevents higher-similarity stale chunks."""
    settings = _make_settings(tmp_path)
    embedder = _SemanticPriorityEmbedder()

    v1 = ingest_stream(
        file_obj=io.BytesIO(b"2024 policy: 18 paid leaves legacy_exact_match."),
        raw_filename="policy_2024.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )
    doc_id = v1.document_id
    v2 = create_new_version_from_stream(
        document_id=doc_id,
        file_obj=io.BytesIO(b"2026 policy: 24 paid leaves annually."),
        raw_filename="policy_2026.txt",
        effective_from="2026-01-01",
        settings=settings,
        embedding_model=embedder,
    )

    # Confirm unrestricted search DOES rank the outdated 2024 chunk higher
    q_vec = embedder.encode(["How many paid leaves? legacy_exact_match"])[0]
    client = get_persistent_client(settings.chroma_dir)
    collection = init_vector_collection(
        client, settings.chroma_collection, embedding_model=settings.embedding_model
    )
    unrestricted = search_chunks(collection, query_embedding=q_vec, top_k=1)
    assert unrestricted[0]["metadata"]["version_id"] == v1.version_id

    # Version-aware current retrieval excludes 2024 and retrieves only 2026
    curr_res = retrieve_version_aware_chunks(
        "How many paid leaves? legacy_exact_match",
        settings,
        mode="current",
        today=FIXED_TODAY,
        embedding_model=embedder,
    )
    assert curr_res.applicable_version_ids == [v2["version_id"]]
    assert [c.version_id for c in curr_res.chunks] == [v2["version_id"]]

    # Historical retrieval for 2024 selects v1 cleanly
    hist_res = retrieve_version_aware_chunks(
        "How many paid leaves in 2024?",
        settings,
        mode="historical",
        as_of_date="2024-06-15",
        today=FIXED_TODAY,
        embedding_model=embedder,
    )
    assert hist_res.applicable_version_ids == [v1.version_id]
    assert [c.version_id for c in hist_res.chunks] == [v1.version_id]


def test_empty_eligible_versions_and_date_before_first_version(tmp_path: Path) -> None:
    """Asking before any document took effect skips Chroma & Gemini cleanly."""
    settings = _make_settings(tmp_path)
    embedder = _SemanticPriorityEmbedder()

    ingest_stream(
        file_obj=io.BytesIO(b"2024 policy: 18 paid leaves."),
        raw_filename="policy_2024.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )

    with (
        patch("backend.app.retrieval.retriever.search_chunks") as mock_search,
        patch("backend.app.retrieval.rag_pipeline.generate_text") as mock_gen,
    ):
        resp = run_rag_pipeline(
            "How many paid leaves?",
            settings,
            mode="historical",
            as_of_date="2020-05-01",
            today=FIXED_TODAY,
            embedding_model=embedder,
        )

    mock_search.assert_not_called()
    mock_gen.assert_not_called()
    assert resp.status == "insufficient_context"
    assert resp.answer == NO_APPLICABLE_HISTORICAL_MESSAGE


def test_freshness_warnings_lifecycle_and_historical_isolation(tmp_path: Path) -> None:
    """Test failed, pending, future-failed, missing/changed monitored warnings and recovery."""
    settings = _make_settings(tmp_path)
    embedder = _SemanticPriorityEmbedder()

    # Setup monitored file + initial version (2024)
    monitored_dir = settings.monitored_dir
    monitored_dir.mkdir(parents=True, exist_ok=True)
    monitored_file = monitored_dir / "leave_policy.txt"
    monitored_file.write_text("2024 paid leaves: 18 days.", encoding="utf-8")

    v1 = ingest_stream(
        file_obj=io.BytesIO(monitored_file.read_bytes()),
        raw_filename="leave_policy.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )
    doc_id = v1.document_id
    register_monitored_file(doc_id, "leave_policy.txt", settings)

    # 1. Newer applicable update fails -> current query warns, historical 2024 query does NOT warn
    with patch(
        "backend.app.services.version_manager.index_document_version",
        side_effect=RuntimeError("Simulated index outage"),
    ):
        failed_v2 = create_new_version_from_stream(
            document_id=doc_id,
            file_obj=io.BytesIO(b"2026 paid leaves: 24 days."),
            raw_filename="leave_2026.txt",
            effective_from="2026-01-01",
            settings=settings,
            embedding_model=embedder,
        )
        assert failed_v2["publication_status"] == "failed"

    with patch(
        "backend.app.retrieval.rag_pipeline.generate_text",
        return_value="Employees receive 18 paid leaves. [S1]",
    ):
        curr_warn = run_rag_pipeline(
            "How many paid leaves?",
            settings,
            mode="current",
            today=FIXED_TODAY,
            embedding_model=embedder,
        )
        hist_clean = run_rag_pipeline(
            "How many paid leaves?",
            settings,
            mode="historical",
            as_of_date="2024-06-15",
            today=FIXED_TODAY,
            embedding_model=embedder,
        )

    assert any("newer failed update" in w for w in curr_warn.warnings)
    assert not any("newer failed update" in w for w in hist_clean.warnings)

    # 2. Successful later update clears the obsolete failed-update warning
    v3 = create_new_version_from_stream(
        document_id=doc_id,
        file_obj=io.BytesIO(b"2026 paid leaves: 24 days."),
        raw_filename="leave_2026_ok.txt",
        effective_from="2026-06-01",
        settings=settings,
        embedding_model=embedder,
    )
    assert v3["publication_status"] == "published"

    with patch(
        "backend.app.retrieval.rag_pipeline.generate_text",
        return_value="Employees receive 24 paid leaves. [S1]",
    ):
        cleared = run_rag_pipeline(
            "How many paid leaves?",
            settings,
            mode="current",
            today=FIXED_TODAY,
            embedding_model=embedder,
        )
    assert not any("newer failed update" in w for w in cleared.warnings)

    # 3. Future-effective failed update (2099) must NOT warn for today (2026-12-11)
    with patch(
        "backend.app.services.version_manager.index_document_version",
        side_effect=RuntimeError("Future failure"),
    ):
        create_new_version_from_stream(
            document_id=doc_id,
            file_obj=io.BytesIO(b"2099 paid leaves: 30 days."),
            raw_filename="leave_2099.txt",
            effective_from="2099-01-01",
            settings=settings,
            embedding_model=embedder,
        )
    with patch(
        "backend.app.retrieval.rag_pipeline.generate_text",
        return_value="Employees receive 24 paid leaves. [S1]",
    ):
        future_fail_resp = run_rag_pipeline(
            "How many paid leaves?",
            settings,
            mode="current",
            today=FIXED_TODAY,
            embedding_model=embedder,
        )
    assert not any("newer failed update" in w for w in future_fail_resp.warnings)

    # 4. Monitored file changed without sync -> warning; after sync -> warning clears; missing -> warning
    monitored_file.write_text("2026 updated paid leaves: 26 days.", encoding="utf-8")
    check_monitored_files_startup(settings)
    changed_search = retrieve_version_aware_chunks(
        "How many paid leaves?",
        settings,
        mode="current",
        today=FIXED_TODAY,
        embedding_model=embedder,
    )
    assert any("unsynchronised changes" in w for w in changed_search.warnings)

    sync_res = sync_monitored_documents(settings, effective_from="2026-12-01", embedding_model=embedder)
    assert sync_res["updated"] == 1
    synced_search = retrieve_version_aware_chunks(
        "How many paid leaves?",
        settings,
        mode="current",
        today=FIXED_TODAY,
        embedding_model=embedder,
    )
    assert not any("unsynchronised changes" in w for w in synced_search.warnings)

    monitored_file.unlink()
    check_monitored_files_startup(settings)
    missing_search = retrieve_version_aware_chunks(
        "How many paid leaves?",
        settings,
        mode="current",
        today=FIXED_TODAY,
        embedding_model=embedder,
    )
    assert any("missing" in w for w in missing_search.warnings)

    # 5. Pending update warning check
    insert_sync_log(
        settings.database_path,
        sync_id="sync-ok",
        document_id=doc_id,
        registered_file="leave_policy.txt",
        checked_at="2026-12-11T12:00:00Z",
        sync_status="unchanged",
    )
    with patch("backend.app.services.version_manager.index_document_version") as mock_idx:
        # Leave version pending by raising nothing and checking pending update row created before publish?
        # Simpler: create pending version directly via DB helper
        from backend.app.database import create_pending_version

        create_pending_version(
            settings.database_path,
            version_id="ver-pending-test",
            document_id=doc_id,
            version_number=99,
            original_filename="pending.txt",
            file_type="txt",
            file_size=20,
            content_hash="abc123",
            stored_file_path="uploads/pending.txt",
            uploaded_at="2026-12-11T12:00:00Z",
            effective_from="2026-12-10",
            effective_date_inferred=False,
            update_source="upload",
        )
    pending_search = retrieve_version_aware_chunks(
        "How many paid leaves?",
        settings,
        mode="current",
        today=FIXED_TODAY,
        embedding_model=embedder,
    )
    assert any("pending update" in w for w in pending_search.warnings)

"""Document vector indexing and semantic similarity retrieval."""

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any

from backend.app.config import Settings
from backend.app.database import (
    get_applicable_version_for_document,
    get_applicable_versions,
    get_document_titles,
    get_existing_document_ids,
    get_failed_newer_updates,
    get_indexed_version_ids,
    get_initial_version_for_document,
    get_latest_sync_log,
    get_pending_newer_updates,
    get_version_by_id,
    init_database,
    update_version_index_status,
)
from backend.app.retrieval.embeddings import (
    DEFAULT_EMBEDDING_DIMENSION,
    embed_query,
    embed_texts,
)
from backend.app.retrieval.temporal import (
    PeriodTarget,
    ResolvedPeriodVersions,
    TemporalInterpretation,
    interpret_temporal_query,
    resolve_period_versions,
)
from backend.app.retrieval.vector_store import (
    build_chroma_metadata,
    check_chunks_exist,
    delete_chunks_by_version,
    format_chunk_source_location,
    get_persistent_client,
    init_vector_collection,
    search_chunks,
    upsert_chunks,
)
from backend.app.schemas.query import RetrievedChunkResult

logger = logging.getLogger(__name__)

_INDEX_LOCKS_GUARD = threading.Lock()
_INDEX_LOCKS: dict[str, threading.Lock] = {}

_REQUIRED_CHUNK_KEYS = {
    "chunk_id",
    "document_id",
    "version_id",
    "version_number",
    "original_filename",
    "file_type",
    "chunk_index",
    "text",
    "token_count",
}


def _get_version_index_lock(version_id: str) -> threading.Lock:
    """Return a per-version lock to prevent concurrent indexing of the same version."""
    with _INDEX_LOCKS_GUARD:
        if version_id not in _INDEX_LOCKS:
            _INDEX_LOCKS[version_id] = threading.Lock()
        return _INDEX_LOCKS[version_id]


def _load_and_validate_processed_chunks(processed_path: Path) -> list[dict[str, Any]]:
    """Read and validate processed chunk JSON created by Phase 1."""
    if not processed_path.is_file():
        raise FileNotFoundError("Processed chunk JSON file is missing.")

    try:
        payload = json.loads(processed_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Processed chunk JSON file is corrupted or unreadable.") from exc

    chunks = payload.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Processed chunk JSON contains no chunks to index.")

    for idx, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk at index {idx} is malformed.")
        missing = _REQUIRED_CHUNK_KEYS - set(chunk.keys())
        if missing:
            raise ValueError(
                f"Chunk at index {idx} is missing required metadata: {', '.join(sorted(missing))}."
            )
        if not isinstance(chunk["text"], str) or not chunk["text"].strip():
            raise ValueError(f"Chunk at index {idx} has empty text.")

    return chunks


def index_document_version(
    version_id: str,
    settings: Settings,
    *,
    chroma_client: Any | None = None,
    embedding_model: Any | None = None,
    expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
) -> dict[str, Any]:
    """Generate embeddings and index all processed chunks for a document version."""
    init_database(settings.database_path)
    lock = _get_version_index_lock(version_id)

    with lock:
        version = get_version_by_id(settings.database_path, version_id)
        if version is None:
            raise KeyError(f"Document version '{version_id}' not found.")

        if version["processing_status"] != "processed":
            raise ValueError(
                f"Version '{version_id}' cannot be indexed because processing_status is "
                f"'{version['processing_status']}'."
            )

        logger.info(
            "Document indexing started: document_id=%s, version_id=%s",
            version["document_id"],
            version_id,
        )

        collection = None
        was_previously_indexed = version.get("index_status") == "indexed"
        try:
            processed_path_val = version.get("processed_file_path")
            if not processed_path_val:
                raise FileNotFoundError("Processed file path is not recorded for this version.")

            chunks = _load_and_validate_processed_chunks(Path(processed_path_val))
            chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
            texts = [str(chunk["text"]) for chunk in chunks]
            metadatas = [build_chroma_metadata(chunk) for chunk in chunks]

            client = chroma_client or get_persistent_client(settings.chroma_dir)
            collection = init_vector_collection(
                client,
                settings.chroma_collection,
                embedding_model=settings.embedding_model,
                embedding_dimension=expected_dimension,
            )

            if was_previously_indexed and check_chunks_exist(collection, chunk_ids):
                logger.info("Duplicate indexing skipped: version_id=%s", version_id)
                return {
                    "document_id": version["document_id"],
                    "version_id": version_id,
                    "version_number": version["version_number"],
                    "index_status": "indexed",
                    "indexed_chunk_count": len(chunk_ids),
                    "skipped": True,
                    "message": "Document is already indexed.",
                }

            update_version_index_status(
                settings.database_path,
                version_id,
                index_status="indexing",
                indexed_at=None,
                indexed_chunk_count=0,
                indexing_error=None,
            )

            embeddings = embed_texts(
                texts,
                model_name=settings.embedding_model,
                device=settings.embedding_device,
                batch_size=settings.embedding_batch_size,
                expected_dimension=expected_dimension,
                model=embedding_model,
            )

            upsert_chunks(
                collection,
                ids=chunk_ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )

            if not check_chunks_exist(collection, chunk_ids):
                raise RuntimeError(
                    "Vector verification failed: not all chunks were persisted in ChromaDB."
                )

            indexed_at = datetime.now(timezone.utc).isoformat()
            update_version_index_status(
                settings.database_path,
                version_id,
                index_status="indexed",
                indexed_at=indexed_at,
                indexed_chunk_count=len(chunk_ids),
                indexing_error=None,
            )

            logger.info(
                "Document indexing completed: version_id=%s, indexed_chunks=%d",
                version_id,
                len(chunk_ids),
            )
            return {
                "document_id": version["document_id"],
                "version_id": version_id,
                "version_number": version["version_number"],
                "index_status": "indexed",
                "indexed_chunk_count": len(chunk_ids),
                "skipped": False,
                "message": "Document indexed successfully.",
            }

        except Exception as exc:
            safe_error = _safe_index_error_message(exc)
            logger.error("Indexing failed for version_id=%s: %s", version_id, safe_error)
            if collection is not None and not was_previously_indexed:
                try:
                    delete_chunks_by_version(collection, version_id)
                except Exception as cleanup_exc:
                    logger.warning(
                        "Failed cleaning up partial vectors for version_id=%s: %s",
                        version_id,
                        cleanup_exc,
                    )
            update_version_index_status(
                settings.database_path,
                version_id,
                index_status="failed",
                indexed_at=None,
                indexed_chunk_count=0,
                indexing_error=safe_error,
            )
            raise RuntimeError(safe_error) from exc


def index_document_by_id(
    document_id: str,
    settings: Settings,
    *,
    chroma_client: Any | None = None,
    embedding_model: Any | None = None,
    expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
) -> dict[str, Any]:
    """Index (or retry indexing) a document's initial processed version."""
    init_database(settings.database_path)
    version = get_initial_version_for_document(settings.database_path, document_id)
    if version is None:
        raise KeyError(f"Document '{document_id}' not found.")

    return index_document_version(
        version["version_id"],
        settings,
        chroma_client=chroma_client,
        embedding_model=embedding_model,
        expected_dimension=expected_dimension,
    )


def _safe_index_error_message(exc: Exception) -> str:
    """Return a concise error message without exposing filesystem paths or secrets."""
    if isinstance(exc, FileNotFoundError):
        return "Processed chunk data file could not be found."
    if isinstance(exc, ValueError):
        return str(exc)
    msg = str(exc).strip()
    if (
        "Incompatible embedding" in msg
        or "Failed to load embedding model" in msg
        or "Failed to generate local embeddings" in msg
        or "Vector verification failed" in msg
    ):
        return msg
    return "Vector indexing failed while storing or verifying embeddings."


def _validate_retrieval_inputs(
    question: str,
    settings: Settings,
    *,
    top_k: int | None = None,
    document_ids: list[str] | None = None,
) -> tuple[str, int, list[str]]:
    """Validate common query parameters and verify requested document IDs exist."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")
    cleaned_question = question.strip()
    if len(cleaned_question) > settings.max_question_length:
        raise ValueError(
            f"Question exceeds maximum length of {settings.max_question_length} characters."
        )

    effective_top_k = settings.top_k if top_k is None else top_k
    if effective_top_k <= 0 or effective_top_k > settings.max_top_k:
        raise ValueError(
            f"top_k must be between 1 and {settings.max_top_k}."
        )

    init_database(settings.database_path)
    normalized_doc_ids = [d.strip() for d in (document_ids or []) if d.strip()]
    if normalized_doc_ids:
        existing_ids = get_existing_document_ids(settings.database_path, normalized_doc_ids)
        missing_ids = [doc_id for doc_id in normalized_doc_ids if doc_id not in existing_ids]
        if missing_ids:
            raise KeyError(f"Unknown document ID(s): {', '.join(missing_ids)}")

    return cleaned_question, effective_top_k, normalized_doc_ids


def collect_freshness_warnings(
    settings: Settings,
    *,
    document_ids: list[str],
    as_of_date: str,
    today: date | None = None,
) -> list[str]:
    """Generate deterministic freshness warnings scoped to documents and target date."""
    if not settings.database_path.exists() or not document_ids:
        return []

    today_iso = (today or date.today()).isoformat()
    warnings: list[str] = []
    seen_docs: set[str] = set()
    check_monitored_source = as_of_date >= today_iso

    for doc_id in document_ids:
        if doc_id in seen_docs:
            continue
        seen_docs.add(doc_id)
        try:
            current = get_applicable_version_for_document(
                settings.database_path, doc_id, as_of_date
            )
            current_eff = current.get("effective_from") if current else None
            current_ver_num = current["version_number"] if current else 0

            failed_newer = get_failed_newer_updates(
                settings.database_path,
                doc_id,
                as_of_date,
                current_effective_from=current_eff,
                current_version_number=current_ver_num,
            )
            if failed_newer:
                warnings.append(
                    f"Document '{doc_id}' has a newer failed update (version "
                    f"{failed_newer[0]['version_number']}); retrieved information may be outdated."
                )

            pending_newer = get_pending_newer_updates(
                settings.database_path,
                doc_id,
                as_of_date,
                current_effective_from=current_eff,
                current_version_number=current_ver_num,
            )
            if pending_newer:
                warnings.append(
                    f"Document '{doc_id}' has a newer pending update (version "
                    f"{pending_newer[0]['version_number']}) not yet published; information may be outdated."
                )

            if check_monitored_source:
                sync_log = get_latest_sync_log(settings.database_path, doc_id)
                if sync_log:
                    sync_status = sync_log["sync_status"]
                    if sync_status == "missing":
                        warnings.append(
                            f"Monitored source for document '{doc_id}' is missing; "
                            "current contents cannot be verified."
                        )
                    elif sync_status == "change_detected":
                        warnings.append(
                            f"Monitored source for document '{doc_id}' has unsynchronised changes; "
                            "stored information may be outdated."
                        )
                    elif sync_status == "failed":
                        warnings.append(
                            f"Latest monitored file synchronisation for document '{doc_id}' failed; "
                            "retaining previous usable version."
                        )
        except Exception:
            continue

    return warnings


def _run_chroma_version_search(
    *,
    query_embedding: list[float],
    settings: Settings,
    top_k: int,
    eligible_version_ids: list[str],
    normalized_doc_ids: list[str],
    version_metadata_map: dict[str, dict[str, Any]],
    document_titles: dict[str, str],
    reference_date: str | None,
    period_label: str | None,
    chroma_client: Any | None = None,
    expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    distance_threshold: float | None = ...,  # type: ignore[assignment]
) -> list[RetrievedChunkResult]:
    """Execute pre-filtered ChromaDB search for a validated eligible version list."""
    if not eligible_version_ids:
        return []

    client = chroma_client or get_persistent_client(settings.chroma_dir)
    collection = init_vector_collection(
        client,
        settings.chroma_collection,
        embedding_model=settings.embedding_model,
        embedding_dimension=expected_dimension,
    )

    raw_results = search_chunks(
        collection,
        query_embedding=query_embedding,
        top_k=top_k,
        version_ids=eligible_version_ids,
        document_ids=normalized_doc_ids or None,
    )

    active_threshold = (
        settings.distance_threshold
        if distance_threshold is ...
        else distance_threshold
    )

    filtered: list[RetrievedChunkResult] = []
    for item in raw_results:
        distance = float(item["cosine_distance"])
        if active_threshold is not None and distance > active_threshold:
            continue
        meta = item["metadata"]
        version_id = str(meta["version_id"])
        doc_id = str(meta["document_id"])
        ver_info = version_metadata_map.get(version_id, {})
        effective_from = ver_info.get("effective_from") or (
            str(meta["effective_from"]) if "effective_from" in meta else None
        )
        similarity = round(1.0 - distance, 6)
        filtered.append(
            RetrievedChunkResult(
                chunk_id=str(meta.get("chunk_id") or item["chunk_id"]),
                document_id=doc_id,
                document_title=document_titles.get(doc_id),
                version_id=version_id,
                version_number=int(meta["version_number"]),
                filename=str(meta["original_filename"]),
                file_type=str(meta["file_type"]),
                effective_from=effective_from,
                reference_date=reference_date,
                period=period_label,
                source_location=str(
                    meta.get("source_location") or format_chunk_source_location(meta)
                ),
                page_number=int(meta["page_number"]) if "page_number" in meta else None,
                line_start=int(meta["line_start"]) if "line_start" in meta else None,
                line_end=int(meta["line_end"]) if "line_end" in meta else None,
                paragraph_start=(
                    int(meta["paragraph_start"]) if "paragraph_start" in meta else None
                ),
                paragraph_end=(
                    int(meta["paragraph_end"]) if "paragraph_end" in meta else None
                ),
                text=str(item["text"]),
                cosine_distance=round(distance, 6),
                cosine_similarity=similarity,
            )
        )
    return filtered


def retrieve_relevant_chunks(
    question: str,
    settings: Settings,
    *,
    top_k: int | None = None,
    document_ids: list[str] | None = None,
    as_of_date: str | None = ...,  # type: ignore[assignment]
    eligible_version_ids: list[str] | None = None,
    version_metadata_map: dict[str, dict[str, Any]] | None = None,
    reference_date: str | None = None,
    period_label: str | None = None,
    query_embedding: list[float] | None = None,
    chroma_client: Any | None = None,
    embedding_model: Any | None = None,
    expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    distance_threshold: float | None = ...,  # type: ignore[assignment]
) -> tuple[list[RetrievedChunkResult], float]:
    """Perform metadata-filtered cosine similarity retrieval over applicable versions."""
    start = time.perf_counter()
    cleaned_question, effective_top_k, normalized_doc_ids = _validate_retrieval_inputs(
        question, settings, top_k=top_k, document_ids=document_ids
    )

    target_date = (
        date.today().isoformat() if as_of_date is ... else as_of_date
    )

    ver_map: dict[str, dict[str, Any]] = dict(version_metadata_map or {})
    if eligible_version_ids is None:
        if target_date is not None:
            applicable_versions = get_applicable_versions(
                settings.database_path,
                target_date,
                document_ids=normalized_doc_ids or None,
            )
            selected_version_ids = [v["version_id"] for v in applicable_versions]
            ver_map = {v["version_id"]: v for v in applicable_versions}
        else:
            selected_version_ids = get_indexed_version_ids(
                settings.database_path,
                document_ids=normalized_doc_ids or None,
                as_of_date=None,
            )
    else:
        selected_version_ids = list(eligible_version_ids)

    if not selected_version_ids:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info("Retrieval skipped: no eligible indexed versions found.")
        return [], latency_ms

    titles = get_document_titles(settings.database_path, normalized_doc_ids or None)
    q_emb = query_embedding or embed_query(
        cleaned_question,
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        expected_dimension=expected_dimension,
        model=embedding_model,
    )

    filtered = _run_chroma_version_search(
        query_embedding=q_emb,
        settings=settings,
        top_k=effective_top_k,
        eligible_version_ids=selected_version_ids,
        normalized_doc_ids=normalized_doc_ids,
        version_metadata_map=ver_map,
        document_titles=titles,
        reference_date=reference_date if reference_date is not None else target_date,
        period_label=period_label,
        chroma_client=chroma_client,
        expected_dimension=expected_dimension,
        distance_threshold=distance_threshold,
    )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "Retrieval completed: eligible_versions=%d, usable_chunks=%d, latency_ms=%.2f",
        len(selected_version_ids),
        len(filtered),
        latency_ms,
    )
    return filtered, latency_ms


@dataclass
class PeriodRetrievalResult:
    """Retrieved chunks and resolved metadata for one query period."""

    period_label: str
    reference_date: str
    applicable_versions: list[dict[str, Any]] = field(default_factory=list)
    applicable_version_ids: list[str] = field(default_factory=list)
    chunks: list[RetrievedChunkResult] = field(default_factory=list)
    coverage_notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class VersionAwareRetrievalResult:
    """Complete temporal interpretation, period retrieval, and freshness output."""

    question: str
    query_mode: str
    status: str  # "resolved" | "clarification_required"
    top_k: int
    reference_date: str | None = None
    comparison_dates: list[str] | None = None
    clarification_message: str | None = None
    applicable_version_ids: list[str] = field(default_factory=list)
    chunks: list[RetrievedChunkResult] = field(default_factory=list)
    period_results: list[PeriodRetrievalResult] = field(default_factory=list)
    temporal_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)


def retrieve_version_aware_chunks(
    question: str,
    settings: Settings,
    *,
    mode: str = "auto",
    as_of_date: str | None = None,
    comparison_dates: list[str] | None = None,
    top_k: int | None = None,
    document_ids: list[str] | None = None,
    today: date | None = None,
    chroma_client: Any | None = None,
    embedding_model: Any | None = None,
    expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    distance_threshold: float | None = ...,  # type: ignore[assignment]
) -> VersionAwareRetrievalResult:
    """Interpret temporal intent, resolve SQLite versions, and search ChromaDB."""
    cleaned_question, effective_top_k, normalized_doc_ids = _validate_retrieval_inputs(
        question, settings, top_k=top_k, document_ids=document_ids
    )

    ref_today = today or date.today()
    temporal_start = time.perf_counter()
    interpretation: TemporalInterpretation = interpret_temporal_query(
        cleaned_question,
        mode=mode,
        as_of_date=as_of_date,
        comparison_dates=comparison_dates,
        today=ref_today,
    )
    if interpretation.status == "clarification_required":
        temporal_ms = round((time.perf_counter() - temporal_start) * 1000, 2)
        logger.info(
            "Temporal clarification required: mode=%s, reason=%s",
            interpretation.mode,
            interpretation.clarification_message,
        )
        return VersionAwareRetrievalResult(
            question=cleaned_question,
            query_mode=interpretation.mode,
            status="clarification_required",
            top_k=effective_top_k,
            reference_date=interpretation.reference_date,
            comparison_dates=interpretation.comparison_dates,
            clarification_message=interpretation.clarification_message,
            temporal_latency_ms=temporal_ms,
        )

    resolved_periods: list[ResolvedPeriodVersions] = []
    for period_target in interpretation.periods:
        resolved = resolve_period_versions(
            settings.database_path,
            period_target,
            document_ids=normalized_doc_ids or None,
            today=ref_today,
        )
        if resolved.status == "clarification_required":
            temporal_ms = round((time.perf_counter() - temporal_start) * 1000, 2)
            logger.info(
                "Period clarification required: mode=%s, period=%s",
                interpretation.mode,
                period_target.label,
            )
            return VersionAwareRetrievalResult(
                question=cleaned_question,
                query_mode=interpretation.mode,
                status="clarification_required",
                top_k=effective_top_k,
                reference_date=interpretation.reference_date,
                comparison_dates=interpretation.comparison_dates,
                clarification_message=resolved.clarification_message,
                temporal_latency_ms=temporal_ms,
            )
        resolved_periods.append(resolved)

    temporal_ms = round((time.perf_counter() - temporal_start) * 1000, 2)

    retrieval_start = time.perf_counter()
    all_eligible_version_ids: list[str] = []
    any_eligible = any(bool(rp.version_ids) for rp in resolved_periods)
    titles = get_document_titles(settings.database_path, normalized_doc_ids or None)

    q_emb: list[float] | None = None
    if any_eligible:
        q_emb = embed_query(
            cleaned_question,
            model_name=settings.embedding_model,
            device=settings.embedding_device,
            expected_dimension=expected_dimension,
            model=embedding_model,
        )

    period_results: list[PeriodRetrievalResult] = []
    combined_chunks: list[RetrievedChunkResult] = []
    all_warnings: list[str] = []

    def _add_warning(msg: str) -> None:
        if msg not in all_warnings:
            all_warnings.append(msg)

    for rp in resolved_periods:
        ver_ids = rp.version_ids
        for vid in ver_ids:
            if vid not in all_eligible_version_ids:
                all_eligible_version_ids.append(vid)

        period_chunks: list[RetrievedChunkResult] = []
        if ver_ids and q_emb is not None:
            ver_map = {v["version_id"]: v for v in rp.versions}
            period_chunks = _run_chroma_version_search(
                query_embedding=q_emb,
                settings=settings,
                top_k=effective_top_k,
                eligible_version_ids=ver_ids,
                normalized_doc_ids=normalized_doc_ids,
                version_metadata_map=ver_map,
                document_titles=titles,
                reference_date=rp.effective_reference_date,
                period_label=rp.period.label,
                chroma_client=chroma_client,
                expected_dimension=expected_dimension,
                distance_threshold=distance_threshold,
            )

        docs_to_warn = normalized_doc_ids or list(
            {c.document_id for c in period_chunks} or titles.keys()
        )
        period_warnings = list(rp.coverage_notes) + collect_freshness_warnings(
            settings,
            document_ids=docs_to_warn,
            as_of_date=rp.effective_reference_date,
            today=ref_today,
        )
        for w in period_warnings:
            _add_warning(w)

        period_results.append(
            PeriodRetrievalResult(
                period_label=rp.period.label,
                reference_date=rp.effective_reference_date,
                applicable_versions=rp.versions,
                applicable_version_ids=ver_ids,
                chunks=period_chunks,
                coverage_notes=list(rp.coverage_notes),
                warnings=period_warnings,
            )
        )
        combined_chunks.extend(period_chunks)

    retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000, 2)
    logger.info(
        "Version-aware retrieval: mode=%s, ref=%s, eligible_versions=%d, chunks=%d, temporal_ms=%.2f, retrieval_ms=%.2f",
        interpretation.mode,
        interpretation.reference_date,
        len(all_eligible_version_ids),
        len(combined_chunks),
        temporal_ms,
        retrieval_ms,
    )

    return VersionAwareRetrievalResult(
        question=cleaned_question,
        query_mode=interpretation.mode,
        status="resolved",
        top_k=effective_top_k,
        reference_date=interpretation.reference_date,
        comparison_dates=interpretation.comparison_dates,
        applicable_version_ids=all_eligible_version_ids,
        chunks=combined_chunks,
        period_results=period_results,
        temporal_latency_ms=temporal_ms,
        retrieval_latency_ms=retrieval_ms,
        warnings=all_warnings,
    )

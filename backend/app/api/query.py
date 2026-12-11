"""Version-aware semantic search and RAG question-answering API endpoints."""

from datetime import date
import logging
import time

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool

from backend.app.config import Settings
from backend.app.database import (
    get_document_titles,
    get_existing_document_ids,
    init_database,
)
from backend.app.retrieval.rag_pipeline import run_rag_pipeline
from backend.app.retrieval.retriever import (
    collect_freshness_warnings,
    retrieve_relevant_chunks,
    retrieve_version_aware_chunks,
)
from backend.app.retrieval.temporal import (
    interpret_temporal_query,
    resolve_period_versions,
)
from backend.app.schemas.query import (
    AskResponse,
    ComparisonSearchGroup,
    QueryRequest,
    SearchResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["Query"])


def _execute_version_aware_search(
    body: QueryRequest, settings: Settings
) -> SearchResponse:
    """Coordinate temporal resolution, SQLite filtering, and ChromaDB search."""
    effective_top_k = body.top_k if body.top_k is not None else settings.top_k
    if effective_top_k <= 0 or effective_top_k > settings.max_top_k:
        raise ValueError(f"top_k must be between 1 and {settings.max_top_k}.")

    if body.document_ids:
        init_database(settings.database_path)
        existing_ids = get_existing_document_ids(
            settings.database_path, body.document_ids
        )
        missing_ids = [
            doc_id for doc_id in body.document_ids if doc_id not in existing_ids
        ]
        if missing_ids:
            raise KeyError(f"Unknown document ID(s): {', '.join(missing_ids)}")

    ref_today = date.today()
    temporal_start = time.perf_counter()
    interpretation = interpret_temporal_query(
        body.question,
        mode=body.mode,
        as_of_date=body.as_of_date,
        comparison_dates=body.comparison_dates,
        today=ref_today,
    )
    if interpretation.status == "clarification_required":
        temporal_ms = round((time.perf_counter() - temporal_start) * 1000, 2)
        return SearchResponse(
            question=body.question,
            query_mode=interpretation.mode,
            status="clarification_required",
            reference_date=interpretation.reference_date,
            comparison_dates=interpretation.comparison_dates,
            top_k=effective_top_k,
            retrieved_chunk_count=0,
            temporal_latency_ms=temporal_ms,
            retrieval_latency_ms=0.0,
            clarification_message=interpretation.clarification_message,
        )

    if interpretation.mode == "comparison":
        bundle = retrieve_version_aware_chunks(
            body.question,
            settings,
            mode=body.mode,
            as_of_date=body.as_of_date,
            comparison_dates=body.comparison_dates,
            top_k=effective_top_k,
            document_ids=body.document_ids,
            today=ref_today,
        )
        if bundle.status == "clarification_required":
            return SearchResponse(
                question=body.question,
                query_mode=bundle.query_mode,
                status="clarification_required",
                reference_date=bundle.reference_date,
                comparison_dates=bundle.comparison_dates,
                top_k=effective_top_k,
                retrieved_chunk_count=0,
                temporal_latency_ms=bundle.temporal_latency_ms,
                retrieval_latency_ms=0.0,
                clarification_message=bundle.clarification_message,
            )

        groups = [
            ComparisonSearchGroup(
                period=pr.period_label,
                reference_date=pr.reference_date,
                applicable_version_ids=pr.applicable_version_ids,
                retrieved_chunk_count=len(pr.chunks),
                results=pr.chunks,
            )
            for pr in bundle.period_results
        ]
        return SearchResponse(
            question=bundle.question,
            query_mode=bundle.query_mode,
            status="resolved",
            reference_date=bundle.reference_date,
            comparison_dates=bundle.comparison_dates,
            applicable_version_ids=bundle.applicable_version_ids,
            top_k=effective_top_k,
            retrieved_chunk_count=len(bundle.chunks),
            temporal_latency_ms=bundle.temporal_latency_ms,
            retrieval_latency_ms=bundle.retrieval_latency_ms,
            results=bundle.chunks,
            comparison_results=groups,
            warnings=bundle.warnings,
        )

    # Single-period search (current or historical)
    period_target = interpretation.periods[0]
    eligible_version_ids: list[str] | None = None
    ver_map: dict[str, dict] | None = None
    coverage_notes: list[str] = []
    effective_ref_date = period_target.as_of_date or ref_today.isoformat()

    if settings.database_path.exists():
        resolved = resolve_period_versions(
            settings.database_path,
            period_target,
            document_ids=body.document_ids or None,
            today=ref_today,
        )
        if resolved.status == "clarification_required":
            temporal_ms = round((time.perf_counter() - temporal_start) * 1000, 2)
            return SearchResponse(
                question=body.question,
                query_mode=interpretation.mode,
                status="clarification_required",
                reference_date=interpretation.reference_date,
                top_k=effective_top_k,
                retrieved_chunk_count=0,
                temporal_latency_ms=temporal_ms,
                retrieval_latency_ms=0.0,
                clarification_message=resolved.clarification_message,
            )
        eligible_version_ids = resolved.version_ids
        ver_map = {v["version_id"]: v for v in resolved.versions}
        coverage_notes = list(resolved.coverage_notes)
        effective_ref_date = resolved.effective_reference_date

    temporal_ms = round((time.perf_counter() - temporal_start) * 1000, 2)

    retrieve_kwargs: dict = {
        "top_k": effective_top_k,
        "document_ids": body.document_ids,
    }
    if eligible_version_ids is not None:
        retrieve_kwargs["as_of_date"] = effective_ref_date
        retrieve_kwargs["eligible_version_ids"] = eligible_version_ids
        retrieve_kwargs["version_metadata_map"] = ver_map
        retrieve_kwargs["reference_date"] = effective_ref_date
        retrieve_kwargs["period_label"] = period_target.label

    results, latency_ms = retrieve_relevant_chunks(
        body.question,
        settings,
        **retrieve_kwargs,
    )

    if body.document_ids:
        docs_for_warnings = list(body.document_ids)
    elif results:
        docs_for_warnings = list({c.document_id for c in results})
    elif settings.database_path.exists():
        docs_for_warnings = list(get_document_titles(settings.database_path).keys())
    else:
        docs_for_warnings = []

    warnings = coverage_notes + collect_freshness_warnings(
        settings,
        document_ids=docs_for_warnings,
        as_of_date=effective_ref_date,
        today=ref_today,
    )

    return SearchResponse(
        question=body.question,
        query_mode=interpretation.mode,
        status="resolved",
        reference_date=interpretation.reference_date,
        applicable_version_ids=eligible_version_ids or [],
        top_k=effective_top_k,
        retrieved_chunk_count=len(results),
        temporal_latency_ms=temporal_ms,
        retrieval_latency_ms=latency_ms,
        results=results,
        warnings=warnings,
    )


@router.post("/search", response_model=SearchResponse)
async def search_documents(
    body: QueryRequest,
    request: Request,
) -> SearchResponse:
    """Perform version-aware semantic similarity search over indexed chunks (no Gemini call)."""
    settings: Settings = request.app.state.settings

    try:
        return await run_in_threadpool(
            _execute_version_aware_search,
            body,
            settings,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc).strip("'\""),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error("Semantic search failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Vector retrieval failed while searching indexed documents.",
        ) from exc


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    body: QueryRequest,
    request: Request,
) -> AskResponse:
    """Resolve temporal scope, retrieve eligible chunks, and generate a grounded Gemini answer."""
    settings: Settings = request.app.state.settings

    try:
        return await run_in_threadpool(
            run_rag_pipeline,
            body.question,
            settings,
            mode=body.mode,
            as_of_date=body.as_of_date,
            comparison_dates=body.comparison_dates,
            top_k=body.top_k,
            document_ids=body.document_ids,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc).strip("'\""),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        ) from exc
    except ConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error("RAG question answering failed: %s", exc)
        msg = str(exc)
        if "Gemini" in msg:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=msg,
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve context or generate an answer.",
        ) from exc

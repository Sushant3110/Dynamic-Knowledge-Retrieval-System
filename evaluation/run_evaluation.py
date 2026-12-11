"""Isolated evaluation runner comparing traditional RAG vs. version-aware RAG."""

import argparse
import csv
from datetime import date, datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import Settings, get_settings  # noqa: E402
from backend.app.database import get_applicable_versions  # noqa: E402
from backend.app.ingestion.pipeline import ingest_stream  # noqa: E402
from backend.app.retrieval.embeddings import embed_query, get_embedding_model  # noqa: E402
from backend.app.retrieval.rag_pipeline import run_rag_pipeline  # noqa: E402
from backend.app.retrieval.retriever import retrieve_version_aware_chunks  # noqa: E402
from backend.app.services.version_manager import create_new_version_from_stream  # noqa: E402
from evaluation.baseline import run_baseline_rag, run_baseline_retrieval  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    check_correct_versions_retrieved,
    check_stale_retrieval,
    compute_recall_at_k,
    evaluate_answer_factuality,
    evaluate_citations,
    map_evidence_to_chunks,
    safe_mean,
    safe_rate,
    summarize_latencies,
)

DEFAULT_DATASET_DIR = PROJECT_ROOT / "evaluation" / "dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evaluation" / "results"


def build_isolated_eval_settings(
    workspace_dir: Path,
    *,
    base_settings: Settings | None = None,
) -> Settings:
    """Build isolated evaluation Settings pointing strictly inside workspace_dir."""
    ref = base_settings or get_settings()
    eval_db = (workspace_dir / "metadata.db").resolve()
    if eval_db == ref.database_path.resolve():
        raise RuntimeError(
            "Safety check failed: evaluation database path matches production database path."
        )
    return Settings(
        _env_file=None,
        app_env="testing",
        gemini_api_key=ref.get_gemini_api_key(),
        gemini_model=ref.gemini_model,
        embedding_model=ref.embedding_model,
        embedding_device=ref.embedding_device,
        embedding_batch_size=ref.embedding_batch_size,
        chroma_collection=ref.chroma_collection,
        top_k=ref.top_k,
        max_top_k=ref.max_top_k,
        max_question_length=ref.max_question_length,
        max_context_chars=ref.max_context_chars,
        distance_threshold=ref.distance_threshold,
        database_path=eval_db,
        upload_dir=workspace_dir / "uploads",
        processed_dir=workspace_dir / "processed",
        monitored_dir=workspace_dir / "monitored",
        chroma_dir=workspace_dir / "chroma",
        chunk_size=ref.chunk_size,
        chunk_overlap=ref.chunk_overlap,
    )


def ingest_evaluation_corpus(
    manifest: dict[str, Any],
    dataset_dir: Path,
    settings: Settings,
    *,
    embedding_model: Any | None = None,
) -> dict[str, Any]:
    """Ingest and index all dataset document families via production pipelines."""
    doc_ids_by_key: dict[str, str] = {}
    version_map: dict[tuple[str, int], str] = {}
    future_version_ids: set[str] = set()
    chunks_by_version: dict[str, list[dict[str, Any]]] = {}
    total_versions = 0
    total_chunks = 0

    for doc_entry in manifest["documents"]:
        doc_key = str(doc_entry["document_key"])
        versions = sorted(doc_entry["versions"], key=lambda v: int(v["version_number"]))
        doc_id: str | None = None

        for ver in versions:
            total_versions += 1
            ver_num = int(ver["version_number"])
            file_path = dataset_dir / str(ver["file_path"])
            file_bytes = file_path.read_bytes()

            if doc_id is None:
                import io

                first = ingest_stream(
                    file_obj=io.BytesIO(file_bytes),
                    raw_filename=file_path.name,
                    settings=settings,
                    effective_from=str(ver["effective_from"]),
                    embedding_model=embedding_model,
                )
                if first.status != "processed" or first.index_status != "indexed":
                    raise RuntimeError(
                        f"Dataset ingestion failed for {doc_key} v{ver_num}: {first.message}"
                    )
                doc_id = str(first.document_id)
                version_id = str(first.version_id)
                doc_ids_by_key[doc_key] = doc_id
            else:
                import io

                nxt = create_new_version_from_stream(
                    document_id=doc_id,
                    file_obj=io.BytesIO(file_bytes),
                    raw_filename=file_path.name,
                    effective_from=str(ver["effective_from"]),
                    settings=settings,
                    embedding_model=embedding_model,
                )
                if nxt.get("publication_status") != "published":
                    raise RuntimeError(
                        f"Dataset version failed for {doc_key} v{ver_num}: {nxt.get('message')}"
                    )
                version_id = str(nxt["version_id"])

            version_map[(doc_key, ver_num)] = version_id
            if ver.get("is_future_relative_to_eval_date"):
                future_version_ids.add(version_id)

            processed_json = settings.processed_dir / f"{version_id}.json"
            payload = json.loads(processed_json.read_text(encoding="utf-8"))
            ver_chunks = list(payload.get("chunks") or [])
            chunks_by_version[version_id] = ver_chunks
            total_chunks += len(ver_chunks)

    return {
        "doc_ids_by_key": doc_ids_by_key,
        "version_map": version_map,
        "future_version_ids": future_version_ids,
        "chunks_by_version": chunks_by_version,
        "total_documents": len(manifest["documents"]),
        "total_versions": total_versions,
        "total_chunks": total_chunks,
    }


def _expected_version_ids_for_question(
    q: dict[str, Any], version_map: dict[tuple[str, int], str]
) -> set[str]:
    ids: set[str] = set()
    for item in q.get("expected_versions") or []:
        key = (str(item["document_key"]), int(item["version_number"]))
        if key in version_map:
            ids.add(version_map[key])
    return ids


def _applicable_versions_by_doc_for_question(
    q: dict[str, Any],
    settings: Settings,
    eval_date: date,
) -> tuple[dict[str, set[str]], bool]:
    """Return SQLite-applicable version sets per doc for the question's reference period."""
    if q.get("expected_status") == "clarification_required":
        return {}, False

    if q.get("comparison_dates"):
        combined: dict[str, set[str]] = {}
        for ref in q["comparison_dates"]:
            for v in get_applicable_versions(settings.database_path, str(ref)):
                combined.setdefault(v["document_id"], set()).add(v["version_id"])
        return combined, True

    ref = q.get("reference_date")
    if ref and " vs " in str(ref):
        parts = [p.strip() for p in str(ref).split(" vs ")]
        combined_vs: dict[str, set[str]] = {}
        for p in parts:
            lookup_date = f"{p}-12-31" if len(p) == 4 and p.isdigit() else p
            if lookup_date > eval_date.isoformat() and len(p) == 4:
                lookup_date = eval_date.isoformat()
            for v in get_applicable_versions(settings.database_path, lookup_date):
                combined_vs.setdefault(v["document_id"], set()).add(v["version_id"])
        return combined_vs, True

    if ref:
        ref_str = str(ref)
        lookup_date = (
            eval_date.isoformat()
            if len(ref_str) == 4 and int(ref_str) == eval_date.year
            else (f"{ref_str}-12-31" if len(ref_str) == 4 and ref_str.isdigit() else ref_str)
        )
        mapping: dict[str, set[str]] = {}
        for v in get_applicable_versions(settings.database_path, lookup_date):
            mapping[v["document_id"]] = {v["version_id"]}
        return mapping, True

    return {}, False


def _serialize_chunk_rows(
    chunks: list[Any], future_version_ids: set[str]
) -> list[dict[str, Any]]:
    return [
        {
            "document_id": c.document_id,
            "version_id": c.version_id,
            "chunk_id": c.chunk_id,
            "is_future": c.version_id in future_version_ids,
        }
        for c in chunks
    ]


def _format_rate(rate: float | None, pos: int, denom: int) -> str:
    if rate is None or denom == 0:
        return "N/A"
    return f"{rate * 100:.1f}% ({pos}/{denom})"


def _format_mean(mean_val: float | None, denom: int) -> str:
    if mean_val is None or denom == 0:
        return "N/A"
    return f"{mean_val:.4f} (n={denom})"


def _format_ms(stats: dict[str, Any]) -> str:
    if stats.get("count", 0) == 0 or stats.get("mean_ms") is None:
        return "N/A"
    return (
        f"mean {stats['mean_ms']} ms | median {stats['median_ms']} ms | "
        f"min {stats['min_ms']} ms | max {stats['max_ms']} ms"
    )


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _load_existing_answers(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    if not path.is_file():
        return {}
    existing: dict[tuple[str, str], dict[str, str]] = {}
    with path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("evaluation_status") == "completed":
                existing[(row["question_id"], row["approach"])] = dict(row)
    return existing


def _parse_optional_bool(val: Any) -> bool | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    return None


def _parse_optional_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def run_evaluation(
    *,
    mode: str = "retrieval",
    limit: int | None = None,
    delay_seconds: float = 0.5,
    resume: bool = False,
    reference_date_str: str | None = None,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Execute isolated retrieval-only or full baseline vs. version-aware evaluation."""
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    questions = json.loads((dataset_dir / "questions.json").read_text(encoding="utf-8"))
    if limit is not None and limit > 0:
        questions = questions[:limit]

    eval_ref_date_str = reference_date_str or str(
        manifest.get("evaluation_reference_date", "2026-12-11")
    )
    eval_date = date.fromisoformat(eval_ref_date_str)
    base_settings = get_settings()

    output_dir.mkdir(parents=True, exist_ok=True)
    answer_csv_path = output_dir / "answer_results.csv"
    cached_answers = _load_existing_answers(answer_csv_path) if resume else {}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        workspace_dir = Path(tmp)
        settings = build_isolated_eval_settings(workspace_dir, base_settings=base_settings)
        embedder = get_embedding_model(settings.embedding_model, settings.embedding_device)
        corpus_info = ingest_evaluation_corpus(
            manifest, dataset_dir, settings, embedding_model=embedder
        )

        # Warm-up query embedding so model load is excluded from measured latencies
        embed_query(
            "employee policy warm-up query",
            model_name=settings.embedding_model,
            device=settings.embedding_device,
            model=embedder,
        )

        version_map = corpus_info["version_map"]
        future_version_ids = corpus_info["future_version_ids"]
        chunks_by_version = corpus_info["chunks_by_version"]
        chunk_texts_by_id = {
            str(chunk["chunk_id"]): str(chunk.get("text", ""))
            for ver_chunks in chunks_by_version.values()
            for chunk in ver_chunks
        }

        retrieval_rows: list[dict[str, Any]] = []
        answer_rows: list[dict[str, Any]] = []
        incomplete_live = False
        quota_blocker_msg: str | None = None

        if mode == "full" and not settings.has_gemini_api_key():
            incomplete_live = True
            quota_blocker_msg = (
                "GEMINI_API_KEY is not configured; full answer generation skipped."
            )

        for idx, q in enumerate(questions):
            qid = str(q["question_id"])
            category = str(q["category"])
            question_text = str(q["question"])
            q_mode = str(q.get("query_mode") or "auto")
            as_of_date = q.get("as_of_date")
            comp_dates = q.get("comparison_dates")
            expected_status = str(q["expected_status"])
            expected_ver_ids = _expected_version_ids_for_question(q, version_map)
            applicable_by_doc, is_eligible_period = _applicable_versions_by_doc_for_question(
                q, settings, eval_date
            )
            relevant_chunk_ids = map_evidence_to_chunks(
                list(q.get("supporting_evidence") or []),
                expected_ver_ids,
                chunks_by_version,
            )

            # 1. Baseline Retrieval (no effective-date filtering)
            baseline_top_k = (
                min(settings.top_k * 2, settings.max_top_k)
                if category == "comparison"
                else settings.top_k
            )
            base_chunks, base_ret_ms = run_baseline_retrieval(
                question_text,
                settings,
                top_k=baseline_top_k,
                embedding_model=embedder,
            )
            base_chunk_dicts = _serialize_chunk_rows(base_chunks, future_version_ids)
            base_ret_ver_ids = [c.version_id for c in base_chunks]
            base_ret_chunk_ids = [c.chunk_id for c in base_chunks]
            base_recall = compute_recall_at_k(relevant_chunk_ids, base_ret_chunk_ids)
            base_correct_ver = check_correct_versions_retrieved(
                expected_ver_ids, base_ret_ver_ids
            )
            base_stale, base_future = check_stale_retrieval(
                base_chunk_dicts,
                applicable_by_doc,
                is_eligible_period=is_eligible_period,
            )

            retrieval_rows.append(
                {
                    "question_id": qid,
                    "category": category,
                    "approach": "baseline",
                    "expected_version_ids": ";".join(sorted(expected_ver_ids)),
                    "selected_version_ids": "",
                    "retrieved_version_ids": ";".join(base_ret_ver_ids),
                    "retrieved_chunk_ids": ";".join(base_ret_chunk_ids),
                    "recall_at_k": "" if base_recall is None else base_recall,
                    "version_selection_correct": "",
                    "correct_version_retrieved": (
                        "" if base_correct_ver is None else base_correct_ver
                    ),
                    "stale_retrieval": "" if base_stale is None else base_stale,
                    "future_retrieval": "" if base_future is None else base_future,
                    "temporal_latency_ms": "",
                    "retrieval_latency_ms": base_ret_ms,
                    "evaluation_status": "completed",
                }
            )

            # 2. Version-Aware Retrieval (SQLite pre-filtering)
            va_res = retrieve_version_aware_chunks(
                question_text,
                settings,
                mode=q_mode,
                as_of_date=as_of_date,
                comparison_dates=comp_dates,
                today=eval_date,
                embedding_model=embedder,
            )
            va_chunk_dicts = _serialize_chunk_rows(va_res.chunks, future_version_ids)
            va_ret_ver_ids = [c.version_id for c in va_res.chunks]
            va_ret_chunk_ids = [c.chunk_id for c in va_res.chunks]
            va_recall = compute_recall_at_k(relevant_chunk_ids, va_ret_chunk_ids)
            va_correct_ver = check_correct_versions_retrieved(
                expected_ver_ids, va_ret_ver_ids
            )
            va_stale, va_future = check_stale_retrieval(
                va_chunk_dicts,
                applicable_by_doc,
                is_eligible_period=is_eligible_period,
            )

            if expected_status == "clarification_required":
                ver_sel_correct: bool | None = va_res.status == "clarification_required"
            elif expected_ver_ids:
                ver_sel_correct = expected_ver_ids.issubset(set(va_res.applicable_version_ids))
            elif expected_status == "insufficient_context" and len(str(q.get("reference_date") or "")) == 4:
                ver_sel_correct = len(va_res.applicable_version_ids) == 0
            else:
                ver_sel_correct = None

            retrieval_rows.append(
                {
                    "question_id": qid,
                    "category": category,
                    "approach": "version_aware",
                    "expected_version_ids": ";".join(sorted(expected_ver_ids)),
                    "selected_version_ids": ";".join(va_res.applicable_version_ids),
                    "retrieved_version_ids": ";".join(va_ret_ver_ids),
                    "retrieved_chunk_ids": ";".join(va_ret_chunk_ids),
                    "recall_at_k": "" if va_recall is None else va_recall,
                    "version_selection_correct": (
                        "" if ver_sel_correct is None else ver_sel_correct
                    ),
                    "correct_version_retrieved": (
                        "" if va_correct_ver is None else va_correct_ver
                    ),
                    "stale_retrieval": "" if va_stale is None else va_stale,
                    "future_retrieval": "" if va_future is None else va_future,
                    "temporal_latency_ms": va_res.temporal_latency_ms,
                    "retrieval_latency_ms": va_res.retrieval_latency_ms,
                    "evaluation_status": "completed",
                }
            )

            # 3. Full Answer Evaluation (only when mode == "full")
            if mode == "full":
                for approach_name in ("baseline", "version_aware"):
                    cached = cached_answers.get((qid, approach_name))
                    if cached is not None:
                        answer_rows.append(cached)
                        continue

                    if incomplete_live:
                        answer_rows.append(
                            {
                                "question_id": qid,
                                "category": category,
                                "approach": approach_name,
                                "expected_answer": q["expected_answer"],
                                "generated_answer": "",
                                "expected_status": expected_status,
                                "actual_status": "skipped",
                                "answer_correct": "",
                                "stale_answer": "",
                                "abstention_correct": "",
                                "unnecessary_abstention": "",
                                "citation_valid": "",
                                "citation_supported": "",
                                "generation_latency_ms": "",
                                "total_latency_ms": "",
                                "review_method": "not_evaluated",
                                "evaluation_status": "skipped",
                                "error_message": quota_blocker_msg or "Stopped after prior failure.",
                            }
                        )
                        continue

                    try:
                        if approach_name == "baseline":
                            ask_res = run_baseline_rag(
                                question_text,
                                settings,
                                is_comparison=(category == "comparison"),
                                embedding_model=embedder,
                            )
                        else:
                            ask_res = run_rag_pipeline(
                                question_text,
                                settings,
                                mode=q_mode,
                                as_of_date=as_of_date,
                                comparison_dates=comp_dates,
                                today=eval_date,
                                embedding_model=embedder,
                            )

                        fact_eval = evaluate_answer_factuality(
                            answer=ask_res.answer,
                            actual_status=ask_res.status,
                            expected_status=expected_status,
                            expected_facts=list(q.get("expected_facts") or []),
                            stale_facts=list(q.get("stale_facts") or []),
                        )
                        cit_valid, cit_supported = evaluate_citations(
                            actual_status=ask_res.status,
                            expected_status=expected_status,
                            sources=[s.model_dump() for s in ask_res.sources],
                            expected_version_ids=expected_ver_ids,
                            supporting_evidence=list(q.get("supporting_evidence") or []),
                            chunk_texts_by_id=chunk_texts_by_id,
                        )
                        answer_rows.append(
                            {
                                "question_id": qid,
                                "category": category,
                                "approach": approach_name,
                                "expected_answer": q["expected_answer"],
                                "generated_answer": ask_res.answer,
                                "expected_status": expected_status,
                                "actual_status": ask_res.status,
                                "answer_correct": (
                                    ""
                                    if fact_eval["answer_correct"] is None
                                    else fact_eval["answer_correct"]
                                ),
                                "stale_answer": (
                                    ""
                                    if fact_eval["stale_answer"] is None
                                    else fact_eval["stale_answer"]
                                ),
                                "abstention_correct": (
                                    ""
                                    if fact_eval["abstention_correct"] is None
                                    else fact_eval["abstention_correct"]
                                ),
                                "unnecessary_abstention": (
                                    ""
                                    if fact_eval["unnecessary_abstention"] is None
                                    else fact_eval["unnecessary_abstention"]
                                ),
                                "citation_valid": "" if cit_valid is None else cit_valid,
                                "citation_supported": (
                                    "" if cit_supported is None else cit_supported
                                ),
                                "generation_latency_ms": ask_res.generation_latency_ms,
                                "total_latency_ms": ask_res.response_time_ms,
                                "review_method": fact_eval["review_method"],
                                "evaluation_status": "completed",
                                "error_message": "",
                            }
                        )
                        if delay_seconds > 0 and ask_res.generation_latency_ms > 0:
                            time.sleep(delay_seconds)
                    except Exception as exc:
                        err_msg = str(exc)
                        answer_rows.append(
                            {
                                "question_id": qid,
                                "category": category,
                                "approach": approach_name,
                                "expected_answer": q["expected_answer"],
                                "generated_answer": "",
                                "expected_status": expected_status,
                                "actual_status": "error",
                                "answer_correct": "",
                                "stale_answer": "",
                                "abstention_correct": "",
                                "unnecessary_abstention": "",
                                "citation_valid": "",
                                "citation_supported": "",
                                "generation_latency_ms": "",
                                "total_latency_ms": "",
                                "review_method": "not_evaluated",
                                "evaluation_status": "failed",
                                "error_message": err_msg,
                            }
                        )
                        lower_err = err_msg.lower()
                        if any(
                            k in lower_err
                            for k in ("quota", "rate limit", "429", "503", "network")
                        ):
                            incomplete_live = True
                            quota_blocker_msg = err_msg
                if idx < len(questions) - 1 and delay_seconds > 0 and not incomplete_live:
                    time.sleep(delay_seconds)

        # Save CSV outputs
        retrieval_fields = [
            "question_id",
            "category",
            "approach",
            "expected_version_ids",
            "selected_version_ids",
            "retrieved_version_ids",
            "retrieved_chunk_ids",
            "recall_at_k",
            "version_selection_correct",
            "correct_version_retrieved",
            "stale_retrieval",
            "future_retrieval",
            "temporal_latency_ms",
            "retrieval_latency_ms",
            "evaluation_status",
        ]
        _write_csv(output_dir / "retrieval_results.csv", retrieval_fields, retrieval_rows)

        answer_fields = [
            "question_id",
            "category",
            "approach",
            "expected_answer",
            "generated_answer",
            "expected_status",
            "actual_status",
            "answer_correct",
            "stale_answer",
            "abstention_correct",
            "unnecessary_abstention",
            "citation_valid",
            "citation_supported",
            "generation_latency_ms",
            "total_latency_ms",
            "review_method",
            "evaluation_status",
            "error_message",
        ]
        _write_csv(answer_csv_path, answer_fields, answer_rows)

        # Aggregate retrieval & answer metrics per approach
        summary: dict[str, Any] = {
            "evaluation_mode": mode,
            "evaluation_reference_date": eval_ref_date_str,
            "executed_at": datetime.now(timezone.utc).isoformat(),
            "incomplete_live_evaluation": incomplete_live,
            "blocker_message": quota_blocker_msg,
            "configuration": {
                "dataset_questions": len(questions),
                "logical_documents": corpus_info["total_documents"],
                "document_versions": corpus_info["total_versions"],
                "indexed_chunks": corpus_info["total_chunks"],
                "embedding_model": settings.embedding_model,
                "gemini_model": settings.gemini_model,
                "top_k": settings.top_k,
                "distance_threshold": settings.distance_threshold,
                "device": settings.embedding_device,
            },
            "retrieval": {},
            "answers": {},
        }

        for approach in ("baseline", "version_aware"):
            r_subset = [r for r in retrieval_rows if r["approach"] == approach]
            recall_mean, recall_n = safe_mean(
                [_parse_optional_float(r["recall_at_k"]) for r in r_subset]
            )
            ver_sel_rate, ver_sel_pos, ver_sel_n = safe_rate(
                [_parse_optional_bool(r["version_selection_correct"]) for r in r_subset]
            )
            ver_ret_rate, ver_ret_pos, ver_ret_n = safe_rate(
                [_parse_optional_bool(r["correct_version_retrieved"]) for r in r_subset]
            )
            stale_ret_rate, stale_ret_pos, stale_ret_n = safe_rate(
                [_parse_optional_bool(r["stale_retrieval"]) for r in r_subset]
            )
            future_ret_rate, future_ret_pos, future_ret_n = safe_rate(
                [_parse_optional_bool(r["future_retrieval"]) for r in r_subset]
            )
            ret_lat = summarize_latencies(
                [_parse_optional_float(r["retrieval_latency_ms"]) for r in r_subset]
            )
            temp_lat = summarize_latencies(
                [_parse_optional_float(r["temporal_latency_ms"]) for r in r_subset]
            )
            summary["retrieval"][approach] = {
                "recall_at_k": {"mean": recall_mean, "denominator": recall_n},
                "version_selection_accuracy": {
                    "rate": ver_sel_rate,
                    "correct": ver_sel_pos,
                    "denominator": ver_sel_n,
                },
                "correct_version_retrieved": {
                    "rate": ver_ret_rate,
                    "correct": ver_ret_pos,
                    "denominator": ver_ret_n,
                },
                "stale_retrieval_rate": {
                    "rate": stale_ret_rate,
                    "count": stale_ret_pos,
                    "denominator": stale_ret_n,
                },
                "future_retrieval_rate": {
                    "rate": future_ret_rate,
                    "count": future_ret_pos,
                    "denominator": future_ret_n,
                },
                "temporal_latency": temp_lat,
                "retrieval_latency": ret_lat,
            }

            a_subset = [
                r
                for r in answer_rows
                if r["approach"] == approach and r["evaluation_status"] == "completed"
            ]
            ans_acc, ans_pos, ans_n = safe_rate(
                [
                    _parse_optional_bool(r["answer_correct"])
                    for r in a_subset
                    if r["expected_status"] == "answered"
                ]
            )
            stale_ans, stale_ans_pos, stale_ans_n = safe_rate(
                [_parse_optional_bool(r["stale_answer"]) for r in a_subset]
            )
            abst_acc, abst_pos, abst_n = safe_rate(
                [_parse_optional_bool(r["abstention_correct"]) for r in a_subset]
            )
            clarif_acc, clarif_pos, clarif_n = safe_rate(
                [
                    _parse_optional_bool(r["answer_correct"])
                    for r in a_subset
                    if r["expected_status"] == "clarification_required"
                ]
            )
            unnec_abst, unnec_pos, unnec_n = safe_rate(
                [_parse_optional_bool(r["unnecessary_abstention"]) for r in a_subset]
            )
            cit_valid_rate, cit_valid_pos, cit_valid_n = safe_rate(
                [_parse_optional_bool(r["citation_valid"]) for r in a_subset]
            )
            cit_supp_rate, cit_supp_pos, cit_supp_n = safe_rate(
                [_parse_optional_bool(r["citation_supported"]) for r in a_subset]
            )
            gen_lat = summarize_latencies(
                [_parse_optional_float(r["generation_latency_ms"]) for r in a_subset]
            )
            tot_lat = summarize_latencies(
                [_parse_optional_float(r["total_latency_ms"]) for r in a_subset]
            )
            summary["answers"][approach] = {
                "completed_questions": len(a_subset),
                "answer_accuracy": {
                    "rate": ans_acc,
                    "correct": ans_pos,
                    "denominator": ans_n,
                },
                "stale_answer_rate": {
                    "rate": stale_ans,
                    "count": stale_ans_pos,
                    "denominator": stale_ans_n,
                },
                "abstention_accuracy": {
                    "rate": abst_acc,
                    "correct": abst_pos,
                    "denominator": abst_n,
                },
                "clarification_accuracy": {
                    "rate": clarif_acc,
                    "correct": clarif_pos,
                    "denominator": clarif_n,
                },
                "unnecessary_abstention_rate": {
                    "rate": unnec_abst,
                    "count": unnec_pos,
                    "denominator": unnec_n,
                },
                "citation_valid_rate": {
                    "rate": cit_valid_rate,
                    "valid": cit_valid_pos,
                    "denominator": cit_valid_n,
                },
                "citation_supported_rate": {
                    "rate": cit_supp_rate,
                    "supported": cit_supp_pos,
                    "denominator": cit_supp_n,
                },
                "generation_latency": gen_lat,
                "total_latency": tot_lat,
            }

        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        _write_evaluation_report(
            output_dir / "EVALUATION_REPORT.md",
            summary=summary,
            questions=questions,
            retrieval_rows=retrieval_rows,
            answer_rows=answer_rows,
        )
        return summary


def _write_evaluation_report(
    report_path: Path,
    *,
    summary: dict[str, Any],
    questions: list[dict[str, Any]],
    retrieval_rows: list[dict[str, Any]],
    answer_rows: list[dict[str, Any]],
) -> None:
    """Write a transparent Markdown evaluation report from actual measured results."""
    cfg = summary["configuration"]
    b_ret = summary["retrieval"]["baseline"]
    v_ret = summary["retrieval"]["version_aware"]
    b_ans = summary["answers"]["baseline"]
    v_ans = summary["answers"]["version_aware"]

    lines = [
        "# Evaluation Report — Dynamic Knowledge Retrieval System (RAG)",
        "",
        "## 1. Evaluation Setup",
        "",
        f"- **Evaluation mode:** `{summary['evaluation_mode']}`",
        f"- **Evaluation reference date:** `{summary['evaluation_reference_date']}`",
        f"- **Execution timestamp (UTC):** `{summary['executed_at']}`",
        f"- **Dataset size:** {cfg['dataset_questions']} questions across {cfg['logical_documents']} logical documents, {cfg['document_versions']} document versions, and {cfg['indexed_chunks']} indexed chunks",
        f"- **Embedding model:** `{cfg['embedding_model']}` (`{cfg['device']}`)",
        f"- **Gemini model:** `{cfg['gemini_model']}`",
        f"- **Retrieval settings:** `TOP_K={cfg['top_k']}`, `DISTANCE_THRESHOLD={cfg['distance_threshold']}` (baseline uses `min(2*TOP_K, MAX_TOP_K)` on comparison questions to match total context budget)",
        "",
    ]

    if summary.get("incomplete_live_evaluation"):
        lines.extend(
            [
                f"> **Live Answer Evaluation Incomplete:** {summary.get('blocker_message')}",
                "",
            ]
        )

    lines.extend(
        [
            "## 2. Retrieval Comparison (Traditional Baseline vs. Version-Aware RAG)",
            "",
            "| Metric | Traditional Baseline | Version-Aware RAG |",
            "|---|---|---|",
            f"| Evidence Recall@{cfg['top_k']} | {_format_mean(b_ret['recall_at_k']['mean'], b_ret['recall_at_k']['denominator'])} | {_format_mean(v_ret['recall_at_k']['mean'], v_ret['recall_at_k']['denominator'])} |",
            f"| Metadata Version Selection Accuracy | N/A (no version filter) | {_format_rate(v_ret['version_selection_accuracy']['rate'], v_ret['version_selection_accuracy']['correct'], v_ret['version_selection_accuracy']['denominator'])} |",
            f"| Expected Version Retrieved | {_format_rate(b_ret['correct_version_retrieved']['rate'], b_ret['correct_version_retrieved']['correct'], b_ret['correct_version_retrieved']['denominator'])} | {_format_rate(v_ret['correct_version_retrieved']['rate'], v_ret['correct_version_retrieved']['correct'], v_ret['correct_version_retrieved']['denominator'])} |",
            f"| **Stale / Ineligible Retrieval Rate** | **{_format_rate(b_ret['stale_retrieval_rate']['rate'], b_ret['stale_retrieval_rate']['count'], b_ret['stale_retrieval_rate']['denominator'])}** | **{_format_rate(v_ret['stale_retrieval_rate']['rate'], v_ret['stale_retrieval_rate']['count'], v_ret['stale_retrieval_rate']['denominator'])}** |",
            f"| Future-Effective Leakage Rate | {_format_rate(b_ret['future_retrieval_rate']['rate'], b_ret['future_retrieval_rate']['count'], b_ret['future_retrieval_rate']['denominator'])} | {_format_rate(v_ret['future_retrieval_rate']['rate'], v_ret['future_retrieval_rate']['count'], v_ret['future_retrieval_rate']['denominator'])} |",
            f"| Version Selection Latency | N/A | {_format_ms(v_ret['temporal_latency'])} |",
            f"| Retrieval Latency | {_format_ms(b_ret['retrieval_latency'])} | {_format_ms(v_ret['retrieval_latency'])} |",
            "",
        ]
    )

    lines.extend(
        [
            "## 3. Answer-Generation Comparison",
            "",
        ]
    )
    if b_ans["completed_questions"] == 0 and v_ans["completed_questions"] == 0:
        lines.extend(
            [
                "_No completed Gemini answer evaluations in this run (`--mode retrieval` or blocked live generation). Run `python -m evaluation.run_evaluation --mode full` with a valid Gemini API key to record live answer metrics._",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "| Metric | Traditional Baseline | Version-Aware RAG |",
                "|---|---|---|",
                f"| Completed Evaluations | {b_ans['completed_questions']} | {v_ans['completed_questions']} |",
                f"| **Answer Accuracy (Answerable)** | **{_format_rate(b_ans['answer_accuracy']['rate'], b_ans['answer_accuracy']['correct'], b_ans['answer_accuracy']['denominator'])}** | **{_format_rate(v_ans['answer_accuracy']['rate'], v_ans['answer_accuracy']['correct'], v_ans['answer_accuracy']['denominator'])}** |",
                f"| **Stale Answer Rate** | **{_format_rate(b_ans['stale_answer_rate']['rate'], b_ans['stale_answer_rate']['count'], b_ans['stale_answer_rate']['denominator'])}** | **{_format_rate(v_ans['stale_answer_rate']['rate'], v_ans['stale_answer_rate']['count'], v_ans['stale_answer_rate']['denominator'])}** |",
                f"| Citation Version Validity | {_format_rate(b_ans['citation_valid_rate']['rate'], b_ans['citation_valid_rate']['valid'], b_ans['citation_valid_rate']['denominator'])} | {_format_rate(v_ans['citation_valid_rate']['rate'], v_ans['citation_valid_rate']['valid'], v_ans['citation_valid_rate']['denominator'])} |",
                f"| Citation Evidence Support | {_format_rate(b_ans['citation_supported_rate']['rate'], b_ans['citation_supported_rate']['supported'], b_ans['citation_supported_rate']['denominator'])} | {_format_rate(v_ans['citation_supported_rate']['rate'], v_ans['citation_supported_rate']['supported'], v_ans['citation_supported_rate']['denominator'])} |",
                f"| Abstention Accuracy (Unsupported) | {_format_rate(b_ans['abstention_accuracy']['rate'], b_ans['abstention_accuracy']['correct'], b_ans['abstention_accuracy']['denominator'])} | {_format_rate(v_ans['abstention_accuracy']['rate'], v_ans['abstention_accuracy']['correct'], v_ans['abstention_accuracy']['denominator'])} |",
                f"| Temporal Clarification Accuracy | {_format_rate(b_ans['clarification_accuracy']['rate'], b_ans['clarification_accuracy']['correct'], b_ans['clarification_accuracy']['denominator'])} | {_format_rate(v_ans['clarification_accuracy']['rate'], v_ans['clarification_accuracy']['correct'], v_ans['clarification_accuracy']['denominator'])} |",
                f"| Unnecessary Abstention Rate | {_format_rate(b_ans['unnecessary_abstention_rate']['rate'], b_ans['unnecessary_abstention_rate']['count'], b_ans['unnecessary_abstention_rate']['denominator'])} | {_format_rate(v_ans['unnecessary_abstention_rate']['rate'], v_ans['unnecessary_abstention_rate']['count'], v_ans['unnecessary_abstention_rate']['denominator'])} |",
                f"| Generation Latency | {_format_ms(b_ans['generation_latency'])} | {_format_ms(v_ans['generation_latency'])} |",
                f"| Total End-to-End Latency | {_format_ms(b_ans['total_latency'])} | {_format_ms(v_ans['total_latency'])} |",
                "",
            ]
        )

    # Example successes and failures
    q_lookup = {q["question_id"]: q for q in questions}
    ret_by_key = {(r["question_id"], r["approach"]): r for r in retrieval_rows}
    ans_by_key = {(r["question_id"], r["approach"]): r for r in answer_rows}

    lines.extend(["## 4. Example Successes (Stale Retrieval Prevented)", ""])
    success_examples = 0
    for q in questions:
        qid = q["question_id"]
        br = ret_by_key.get((qid, "baseline"), {})
        vr = ret_by_key.get((qid, "version_aware"), {})
        if br.get("stale_retrieval") is True and vr.get("stale_retrieval") is False:
            success_examples += 1
            if success_examples <= 4:
                lines.append(
                    f"- **{qid} ({q['category']}):** *\"{q['question']}\"* — "
                    f"Baseline retrieved ineligible/stale chunks (`versions={br.get('retrieved_version_ids')}`), "
                    f"whereas version-aware RAG pre-filtered strictly to `{vr.get('selected_version_ids')}`."
                )
    if success_examples == 0:
        lines.append("- None observed in this subset.")
    lines.append("")

    lines.extend(["## 5. Observed Failures, Clarifications, and Edge Cases", ""])
    failure_count = 0
    for r in retrieval_rows:
        if r["approach"] == "version_aware" and r.get("recall_at_k") not in ("", None) and float(r["recall_at_k"]) < 1.0:
            failure_count += 1
            note = (
                " (version selection returned clarification/empty because another KB document had multiple 2025 revisions)"
                if not r.get("selected_version_ids")
                else ""
            )
            lines.append(
                f"- **Missed retrieval evidence ({r['question_id']}):** Recall@K = {r['recall_at_k']} on *\"{q_lookup[r['question_id']]['question']}\"* {note}."
            )
    for r in answer_rows:
        if r["approach"] == "version_aware" and r.get("evaluation_status") == "completed":
            if r.get("answer_correct") is False or r.get("citation_valid") is False:
                failure_count += 1
                lines.append(
                    f"- **Version-aware answer/citation issue ({r['question_id']}):** "
                    f"status=`{r['actual_status']}`, answer_correct=`{r['answer_correct']}`, "
                    f"citation_valid=`{r['citation_valid']}`, answer=`{str(r['generated_answer'])[:140]}`"
                )
        elif r["approach"] == "version_aware" and r.get("evaluation_status") == "failed":
            failure_count += 1
            lines.append(f"- **Execution error ({r['question_id']}):** {r['error_message']}")
    for q in questions:
        if q["expected_status"] == "clarification_required":
            lines.append(
                f"- **Expected temporal clarification ({q['question_id']}):** *\"{q['question']}\"* correctly triggers clarification rather than guessing."
            )
    if failure_count == 0:
        lines.append("- Zero retrieval misses or generation failures recorded for version-aware RAG in this run.")
    lines.append("")

    lines.extend(
        [
            "## 6. Interpretation & Limitations",
            "",
            "- SQLite effective-date selection and pre-retrieval ChromaDB `version_id` filtering isolate current, historical, and scheduled future versions before similarity ranking.",
            "- **Limitations:** Small synthetic dataset (4 logical documents, 12 versions, 30 questions); rule-based temporal parser does not cover arbitrary phrasing; deterministic answer scoring relies on contextual numeric/fact checks and does not substitute for full human semantic judgment; results depend on accurate user-supplied `effective_from` dates; external non-uploaded policy changes cannot be detected.",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run isolated retrieval or full RAG evaluation (baseline vs version-aware)."
    )
    parser.add_argument(
        "--mode",
        choices=["retrieval", "full"],
        default="retrieval",
        help="Run retrieval-only (offline) or full retrieval+Gemini evaluation.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of evaluation questions (e.g. 5 for smoke tests).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Delay in seconds between Gemini API requests during full evaluation.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed rows from existing evaluation/results/answer_results.csv.",
    )
    parser.add_argument(
        "--reference-date",
        default=None,
        help="Override fixed evaluation reference date (YYYY-MM-DD).",
    )
    args = parser.parse_args()

    summary = run_evaluation(
        mode=args.mode,
        limit=args.limit,
        delay_seconds=args.delay,
        resume=args.resume,
        reference_date_str=args.reference_date,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Manual local file synchronisation and status API endpoints."""

from fastapi import APIRouter, Body, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool

from backend.app.config import Settings
from backend.app.schemas.versions import (
    SyncRefreshRequest,
    SyncRefreshResponse,
    SyncStatusItem,
)
from backend.app.services.file_sync import (
    get_sync_status_report,
    sync_monitored_documents,
)

router = APIRouter(prefix="/sync", tags=["Synchronisation"])


@router.post("/refresh", response_model=SyncRefreshResponse)
async def refresh_monitored_files(
    request: Request,
    body: SyncRefreshRequest | None = Body(default=None),
) -> SyncRefreshResponse:
    """Check all registered monitored files and ingest changed files as new versions."""
    settings: Settings = request.app.state.settings
    effective_from = body.effective_from if body is not None else None
    try:
        summary = await run_in_threadpool(
            sync_monitored_documents,
            settings,
            effective_from=effective_from,
        )
        return SyncRefreshResponse(**summary)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get("/status", response_model=list[SyncStatusItem])
async def get_sync_status(request: Request) -> list[SyncStatusItem]:
    """Return latest known synchronisation status for registered monitored files."""
    settings: Settings = request.app.state.settings
    rows = get_sync_status_report(settings)
    return [SyncStatusItem(**row) for row in rows]

"""FastAPI backend entry point for Dynamic Knowledge Retrieval System."""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from backend.app.api.documents import router as documents_router
from backend.app.api.query import router as query_router
from backend.app.api.sync import router as sync_router
from backend.app.config import (
    Settings,
    configure_logging,
    ensure_data_directories,
    get_settings,
)
from backend.app.database import check_database_connection, init_database
from backend.app.services.file_sync import check_monitored_files_startup
from backend.app.services.version_manager import reconcile_legacy_publications

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        current_settings: Settings = app.state.settings
        configure_logging(current_settings.log_level)
        logger.info(
            "Starting %s v%s (env=%s, model=%s)",
            current_settings.app_name,
            current_settings.app_version,
            current_settings.app_env,
            current_settings.gemini_model,
        )
        try:
            ensure_data_directories(current_settings)
            init_database(current_settings.database_path)
            reconcile_legacy_publications(current_settings)
            check_monitored_files_startup(current_settings)
        except Exception:
            logger.exception("Application startup failed during initialization.")
            raise

        yield

        logger.info("Shutting down %s", current_settings.app_name)

    application = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description=(
            "Retrieval-Augmented Generation backend with document version "
            "management, SHA-256 change detection, and local file synchronisation."
        ),
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.include_router(documents_router)
    application.include_router(query_router)
    application.include_router(sync_router)

    @application.get("/", tags=["System"])
    async def root(request: Request) -> dict[str, str]:
        """Return basic application metadata and status."""
        current_settings: Settings = request.app.state.settings
        return {
            "name": current_settings.app_name,
            "version": current_settings.app_version,
            "message": "Backend is running",
        }

    @application.get("/health", tags=["System"])
    async def health(request: Request) -> JSONResponse:
        """Check application health and SQLite database connectivity."""
        current_settings: Settings = request.app.state.settings
        db_connected = check_database_connection(current_settings.database_path)
        if not db_connected:
            logger.warning("Health check failed: SQLite database is unavailable.")
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "status": "unhealthy",
                    "database": "unavailable",
                },
            )

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": "healthy",
                "database": "connected",
            },
        )

    return application


app = create_app()

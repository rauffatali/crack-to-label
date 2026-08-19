"""
Crack-to-Label Web API – FastAPI application entry-point.

Run from the project root with:
    python -m uvicorn gui.web.backend.main:app --host 127.0.0.1 --port 7878 --reload

Or directly:
    python gui/web/backend/main.py
"""

from __future__ import annotations

import logging
import sys
import uuid
from pathlib import Path

# Ensure project root is on sys.path so `core.*` imports work regardless of CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Third-party imports (after path fix)
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from gui.web.backend.api import (  # noqa: E402  (import after sys.path patch)
    ai,
    annotations,
    collector,
    dataset,
    export,
    images,
    miirag,
    miirag_active_model,
    miirag_jobs,
    miirag_project,
    settings,
    trainer,
    trainer_checkpoint_dispatch,
    trainer_readiness_dispatch,
    trainer_snapshot_execution_dispatch,
    trainer_task_dispatch,
)
from gui.web.backend.miirag_capture import MIIRAGCaptureMiddleware  # noqa: E402

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
BACKEND_INSTANCE_ID = uuid.uuid4().hex

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Crack-to-Label Web API",
    description=(
        "REST + WebSocket backend for the crack-to-label image annotation tool. "
        "Supports dataset loading, annotation CRUD, AI model inference, "
        "export and live progress streaming."
    ),
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
)

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

# MIIRAG observes the existing prediction/save routes without changing their
# request/response contracts. Capture is opt-in through the Human Loop config
# and is best-effort, so annotation work never fails because feedback logging
# fails.
app.add_middleware(MIIRAGCaptureMiddleware)

# CORS – allow the Vite dev server and common localhost origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",  # Vite default
        "http://localhost:3000",  # CRA / other dev servers
        "http://localhost:7878",  # Same-origin when serving the SPA
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:7878",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Mount API routers
# ---------------------------------------------------------------------------

# HTTP routers (all under /api/*)
app.include_router(dataset.router)
app.include_router(images.router)
app.include_router(
    annotations.router
)  # uses prefix-free paths like /api/images/{id}/annotations
app.include_router(ai.router)
app.include_router(settings.router)
app.include_router(export.router)
app.include_router(collector.router)
# Task-aware checkpoint routes come first because the Phase 1 acquisition
# schema was Detection-only. Source-readiness dispatch reuses expensive source
# scans for paging/subset selection. Snapshot execution dispatch makes READY
# immutable snapshots authoritative for real-training parameters/checkpoints,
# then task dispatch overrides the remaining Detection-specific internals.
app.include_router(trainer_checkpoint_dispatch.router)
app.include_router(trainer_readiness_dispatch.router)
app.include_router(trainer_snapshot_execution_dispatch.router)
app.include_router(trainer_task_dispatch.router)
app.include_router(trainer.router)
app.include_router(miirag.router)
app.include_router(miirag_project.router)
app.include_router(miirag_jobs.router)
app.include_router(miirag_active_model.router, prefix="/api/miirag")

app.include_router(ai.ws_router)
app.include_router(export.ws_router)
app.include_router(dataset.ws_router)
app.include_router(collector.ws_router)


@app.on_event("startup")
def initialize_trainer_execution_registry() -> None:
    """Reconcile durable task-aware local Trainer runs before serving requests."""
    trainer_task_dispatch.initialize_task_aware_services()


@app.on_event("shutdown")
def shutdown_trainer_execution_workers() -> None:
    """Do not leave Trainer-owned workers or downloads after deliberate app exit."""
    trainer_checkpoint_dispatch.shutdown_checkpoint_acquisition()
    trainer.shutdown_local_execution()

# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


@app.get("/api/health", tags=["meta"])
def health() -> dict:
    """Lightweight liveness probe."""
    return {
        "status": "ok",
        "version": "1.0.0",
        "backend_instance_id": BACKEND_INSTANCE_ID,
    }


# ---------------------------------------------------------------------------
# Global exception handler – return JSON for unhandled 500s
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception for %s %s", request.method, request.url)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {type(exc).__name__}: {exc}"},
    )


# ---------------------------------------------------------------------------
# Serve the compiled React / Vue frontend SPA (optional)
#
# When the frontend is built (``npm run build`` → dist/) we mount its assets
# and fall back to index.html for any non-API route so client-side routing
# works correctly.
# ---------------------------------------------------------------------------

FRONTEND_DIST = Path(__file__).parent.parent / "frontend" / "dist"

if FRONTEND_DIST.exists():
    logger.info("Serving frontend SPA from: %s", FRONTEND_DIST)

    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount(
            "/assets",
            StaticFiles(directory=str(assets_dir)),
            name="assets",
        )

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        """Single-page app fallback (serve index.html for non-API routes)."""
        index_html = FRONTEND_DIST / "index.html"
        if index_html.exists():
            return FileResponse(str(index_html))
        return FileResponse(str(FRONTEND_DIST / "index.html"))  # will 404 naturally
else:
    logger.info(
        "Frontend dist not found at '%s' – API-only mode active. "
        "Run 'npm run build' inside gui/web/frontend/ to enable SPA serving.",
        FRONTEND_DIST,
    )

# ---------------------------------------------------------------------------
# Development entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    logger.info("Starting Crack-to-Label web server on http://127.0.0.1:7878")
    logger.info("Project root: %s", PROJECT_ROOT)
    logger.info("API docs:     http://127.0.0.1:7878/api/docs")

    uvicorn.run(
        "gui.web.backend.main:app",
        host="127.0.0.1",
        port=7878,
        reload=True,
        reload_dirs=[str(PROJECT_ROOT)],
        log_level="info",
    )
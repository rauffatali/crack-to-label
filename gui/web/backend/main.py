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
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure the project root (crack-to-label/) is on sys.path so that
# ``from core.xxx import ...`` imports work correctly regardless of the
# working directory from which uvicorn is invoked.
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
# Resolves:  gui/web/backend/main.py
#         →  gui/web/backend/
#         →  gui/web/
#         →  gui/
#         →  crack-to-label/   (project root)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Standard library / third-party imports (after path fix)
# ---------------------------------------------------------------------------

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ---------------------------------------------------------------------------
# Internal routers
# ---------------------------------------------------------------------------
from gui.web.backend.api import (  # noqa: E402  (import after sys.path patch)
    ai,
    annotations,
    collector,
    dataset,
    export,
    images,
    settings,
)

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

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
# CORS – allow the Vite dev server and common localhost origins
# ---------------------------------------------------------------------------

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

# WebSocket routers (paths like /ws/ai/progress, /ws/export/{job_id})
app.include_router(ai.ws_router)
app.include_router(export.ws_router)
app.include_router(dataset.ws_router)
app.include_router(collector.ws_router)

# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


@app.get("/api/health", tags=["meta"])
def health() -> dict:
    """Lightweight liveness probe."""
    return {"status": "ok", "version": "1.0.0"}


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

    # Mount the compiled assets (JS/CSS chunks)
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount(
            "/assets",
            StaticFiles(directory=str(assets_dir)),
            name="assets",
        )

    # Catch-all: serve index.html for any path that doesn't match an API route
    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        """
        Single-page application fallback.

        Any request that reaches this handler (i.e. did not match an /api/*
        or /ws/* route) receives the compiled index.html so that the frontend
        router can handle it.
        """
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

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
    ai_status_dispatch,
    annotations,
    collector,
    dataset,
    dataset_load_dispatch,
    export,
    images,
    miirag,
    miirag_active_model,
    miirag_baseline_adoption_dispatch,
    miirag_campaigns,
    miirag_jobs,
    miirag_lifecycle_guard_dispatch,
    miirag_project,
    miirag_review_session,
    miirag_session_control,
    miirag_trainer_bridge,
    miirag_trainer_inventory,
    miirag_workflow,
    settings,
    trainer,
    trainer_checkpoint_dispatch,
    trainer_dataset_context,
    trainer_fast_finalize_dispatch,
    trainer_human_loop_parameter_defaults,
    trainer_preparation_progress,
    trainer_readiness_dispatch,
    trainer_results,
    trainer_run_restart_dispatch,
    trainer_snapshot_execution_dispatch,
    trainer_snapshot_fast_io,
    trainer_snapshot_progress_dispatch,
    trainer_snapshot_resume_dispatch,
    trainer_split_checkpoint_guard,
    trainer_split_singleflight,
    trainer_task_dispatch,
    trainer_ux_diagnostics,
)
from core.trainer.completion_read_policy import (  # noqa: E402
    install_passive_completed_run_policy,
)
from gui.web.backend.miirag_capture import MIIRAGCaptureMiddleware  # noqa: E402
from gui.web.backend.prediction_diagnostics import PredictionDiagnosticsMiddleware  # noqa: E402
from gui.web.backend.services.trainer_dataset_context import (  # noqa: E402
    install_trainer_planning_context,
)
from gui.web.backend.services.trainer_output_registration import (  # noqa: E402
    install_export_training_registration,
)

# Clean COMPLETED/COMPLETED Trainer pairs are read-only state. Install this
# before any run service is constructed so ordinary polling never re-enters the
# historical exit-zero repair path or appends/fsyncs duplicate diagnostics.
install_passive_completed_run_policy()
# Human Loop feedback batches are Trainer inputs, not annotation sessions.
# Install the Trainer-only planning view before any Trainer request is served.
install_trainer_planning_context(trainer)
# Successful web Sync exports become canonical Trainer app-output content while
# retaining the existing explicit approval gate.  Core export remains generic.
install_export_training_registration(export)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
BACKEND_INSTANCE_ID = uuid.uuid4().hex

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

# MIIRAG observes the existing prediction/save routes without changing their
# request/response contracts. Diagnostics add only structured server logs and
# do not alter the Annotator response shape.
app.add_middleware(MIIRAGCaptureMiddleware)
app.add_middleware(PredictionDiagnosticsMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://localhost:7878",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:7878",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# HTTP routers (all under /api/*). Expensive split planning is single-flight and
# guarded until a required pretrained checkpoint has resolved. Duplicate requests
# therefore share the first result instead of resetting progress or rescanning data.
# The cached Finalize route also reuses the exact prepared plan instead of
# rescanning the dataset.
#
# Dataset load replacement is transactional and intentionally mounted before the
# legacy dataset router so a failed switch cannot destroy the active session.
app.include_router(dataset_load_dispatch.router)
app.include_router(dataset.router)
app.include_router(images.router)
app.include_router(annotations.router)
# Readiness flags are authoritative. Mount this before the legacy AI router so
# a stale transitional message (for example "Finalising…") cannot survive after
# the runner is loaded and inference is already available.
app.include_router(ai_status_dispatch.router)
app.include_router(ai.router)
app.include_router(settings.router)
app.include_router(export.router)
app.include_router(collector.router)
app.include_router(trainer_checkpoint_dispatch.router)
# Fail-closed Human Loop/Trainer lifecycle guards must be mounted before every
# legacy route they shadow. The UI is never the sole authority for an illegal
# lifecycle transition.
app.include_router(miirag_lifecycle_guard_dispatch.router)
# The isolated context route must precede readiness/planning routes so a Human
# Loop handoff can bind its frozen batch without replacing the Annotator dataset.
app.include_router(trainer_dataset_context.router)
# Human Loop candidate training inherits the active parent resolution as an
# editable Trainer default. This dispatch shadows only the parameter-schema read
# and delegates every non-Human-Loop case to the normal Trainer implementation.
app.include_router(trainer_human_loop_parameter_defaults.router)
app.include_router(trainer_readiness_dispatch.router)
app.include_router(trainer_snapshot_resume_dispatch.router)
app.include_router(trainer_snapshot_execution_dispatch.router)
app.include_router(trainer_run_restart_dispatch.router)
app.include_router(trainer_split_singleflight.router)
app.include_router(trainer_split_checkpoint_guard.router)
app.include_router(trainer_fast_finalize_dispatch.router)
app.include_router(trainer_preparation_progress.router)
app.include_router(trainer_snapshot_progress_dispatch.router)
app.include_router(trainer_ux_diagnostics.router)
app.include_router(trainer_results.router)
app.include_router(trainer_task_dispatch.router)
app.include_router(trainer.router)
app.include_router(miirag.router)
app.include_router(miirag_project.router)
app.include_router(miirag_jobs.router)
# Inventory is mounted before the broader bridge because both expose the legacy
# GET /api/miirag/trainer-runs path. The inventory route is a passive projection
# of the exact durable Trainer registry; mutation/adoption routes remain bridge-owned.
app.include_router(miirag_trainer_inventory.router)
# Baseline adoption uses Setup's currently loaded dataset when Human Loop has not
# been dataset-bound yet, then delegates to the verified bridge implementation.
app.include_router(miirag_baseline_adoption_dispatch.router)
app.include_router(miirag_trainer_bridge.router)
# Campaign and review-session routes are model-bound orchestration around the
# existing Annotator; neither route owns or replaces the Setup dataset session.
app.include_router(miirag_campaigns.router)
app.include_router(miirag_review_session.router)
# Explicit user controls close review/campaign state or detach Setup's live dataset
# binding without deleting experiment evidence.
app.include_router(miirag_session_control.router)
app.include_router(miirag_workflow.router)
app.include_router(miirag_active_model.router, prefix="/api/miirag")

app.include_router(ai.ws_router)
app.include_router(export.ws_router)
app.include_router(dataset.ws_router)
app.include_router(collector.ws_router)


@app.on_event("startup")
def initialize_trainer_execution_registry() -> None:
    """Reconcile durable task-aware local Trainer runs before serving requests."""
    # Install bounded Windows sharing-lock retries before the resumable service
    # opens/reconciles its durable registry. This also covers Resume after a
    # backend restart, not only snapshots created in the current browser session.
    trainer_snapshot_fast_io.install_snapshot_fast_io()
    trainer_snapshot_resume_dispatch.initialize_resumable_snapshot_services()


@app.on_event("shutdown")
def shutdown_trainer_execution_workers() -> None:
    """Do not leave Trainer-owned workers or downloads after deliberate app exit."""
    trainer_checkpoint_dispatch.shutdown_checkpoint_acquisition()
    trainer.shutdown_local_execution()


@app.get("/api/health", tags=["meta"])
def health() -> dict:
    return {
        "status": "ok",
        "version": "1.0.0",
        "backend_instance_id": BACKEND_INSTANCE_ID,
    }


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception for %s %s", request.method, request.url)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {type(exc).__name__}: {exc}"},
    )


FRONTEND_DIST = Path(__file__).parent.parent / "frontend" / "dist"

if FRONTEND_DIST.exists():
    logger.info("Serving frontend SPA from: %s", FRONTEND_DIST)
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        index_html = FRONTEND_DIST / "index.html"
        if index_html.exists():
            return FileResponse(str(index_html))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
else:
    logger.info(
        "Frontend dist not found at '%s' – API-only mode active. "
        "Run 'npm run build' inside gui/web/frontend/ to enable SPA serving.",
        FRONTEND_DIST,
    )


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
        log_level="info",
    )

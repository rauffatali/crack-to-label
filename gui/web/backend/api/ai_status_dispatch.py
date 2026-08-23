"""Authoritative AI status projection.

The session keeps the last transitional loading message for diagnostics.  Once a
runner is installed, however, ``loaded=True`` and ``loading=False`` are the
source of truth for user-facing readiness.  This route is mounted before the
legacy AI router so a stale message such as ``Finalising…`` cannot make the
Annotator look half-loaded after inference is already available.
"""

from __future__ import annotations

from fastapi import APIRouter

from ..schemas import AIStatusResponse
from . import ai


router = APIRouter(prefix="/api/ai", tags=["ai-status"])


@router.get("/status", response_model=AIStatusResponse)
def authoritative_ai_status() -> AIStatusResponse:
    status = ai.ai_status()
    if bool(status.loaded) and not bool(status.loading):
        return status.model_copy(update={"progress": 1.0, "message": "Ready"})
    return status

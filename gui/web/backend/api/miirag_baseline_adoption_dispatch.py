"""Dataset-binding guard for adopting a completed Trainer run as Human Loop V0.

Setup owns the currently loaded dataset. Human Loop should not force the user to
configure that same path a second time before baseline adoption. This dispatch
route is mounted before the legacy MIIRAG Trainer bridge and delegates the actual
verified checkpoint adoption to that bridge after ensuring dataset ownership is
consistent.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException

from core.miirag.project_config import resolve_project_config, update_local_config
from ..session import get_session
from . import miirag_trainer_bridge


router = APIRouter(prefix="/api/miirag", tags=["miirag-baseline-adoption"])


def _normalised(path: Path) -> str:
    text = str(path.expanduser().resolve(strict=False))
    return text.casefold() if os.name == "nt" else text


def _ensure_dataset_binding() -> Path:
    """Return the dataset Human Loop should own, binding Setup's dataset once.

    Existing MIIRAG dataset identity is never silently overwritten. If no path
    has been configured yet, the dataset currently loaded by Setup becomes the
    Human Loop dataset and is persisted before model registration.
    """

    resolved = resolve_project_config()
    configured_raw = str(dict(resolved.get("dataset") or {}).get("path", "") or "").strip()
    session = get_session()
    loaded_raw = str(getattr(session, "dataset_path", "") or "").strip()

    if configured_raw:
        configured = Path(configured_raw).expanduser().resolve(strict=False)
        if not configured.is_dir():
            raise HTTPException(status_code=409, detail="The configured MIIRAG dataset is unavailable.")
        if loaded_raw:
            loaded = Path(loaded_raw).expanduser().resolve(strict=False)
            if _normalised(configured) != _normalised(loaded):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "The dataset loaded in Setup differs from the dataset already bound to Human Loop. "
                        "Return to Setup and load the Human Loop dataset before adopting a baseline."
                    ),
                )
        return configured

    if not loaded_raw:
        raise HTTPException(
            status_code=409,
            detail="Load a dataset in Setup before adopting a Human Loop baseline.",
        )

    loaded = Path(loaded_raw).expanduser().resolve(strict=False)
    if not loaded.is_dir():
        raise HTTPException(status_code=409, detail="The dataset loaded in Setup is unavailable.")

    try:
        update_local_config({"dataset": {"path": str(loaded)}})
    except (OSError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Human Loop could not bind the dataset currently loaded in Setup: {exc}",
        ) from exc
    return loaded


@router.post("/models/baseline/from-trainer")
def adopt_baseline_from_trainer(
    body: miirag_trainer_bridge.AdoptTrainerRunPayload,
) -> dict:
    _ensure_dataset_binding()
    return miirag_trainer_bridge.adopt_baseline_from_trainer(body)

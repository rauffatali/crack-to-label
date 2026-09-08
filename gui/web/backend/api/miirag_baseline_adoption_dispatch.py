"""Dataset-binding guard for adopting completed Trainer runs as Human Loop baselines.

Setup owns the currently loaded dataset. Human Loop should not force the user to
configure that same path a second time before baseline adoption or adaptation.
Initial adoption and baseline replacement both require a completed verified Trainer
run. Preparing the next candidate also binds Setup's dataset before delegating to
the verified Trainer bridge, so feedback-ready Human Loop cycles do not fail merely
because the legacy machine-local dataset path has not yet been persisted.
Replacing an active baseline is allowed only before a frozen Trainer/candidate
handoff and closes the current review context before switching lineage.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException

from core.miirag.lifecycle import ModelVersionEntry, ModelVersionStatus
from core.miirag.project_config import resolve_project_config, update_local_config
from ..session import get_session
from . import miirag_trainer_bridge


router = APIRouter(prefix="/api/miirag", tags=["miirag-baseline-adoption"])
_TERMINAL_HANDOFF_STATUSES = {"cancelled", "candidate_registered"}


def _normalised(path: Path) -> str:
    text = str(path.expanduser().resolve(strict=False))
    return text.casefold() if os.name == "nt" else text


def _ensure_dataset_binding() -> Path:
    """Return the dataset Human Loop should own, binding Setup's dataset once.

    Existing MIIRAG dataset identity is never silently overwritten. If no path
    has been configured yet, the dataset currently loaded by Setup becomes the
    Human Loop dataset and is persisted before model registration or adaptation.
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
                        "Return to Setup and load the Human Loop dataset before continuing."
                    ),
                )
        return configured

    if not loaded_raw:
        raise HTTPException(
            status_code=409,
            detail="Load a dataset in Setup before continuing the Human Loop workflow.",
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


def _pending_handoff(service) -> str | None:
    """Return one durable non-terminal Trainer handoff id, if present."""

    root = service.root / "trainer_handoffs"
    if not root.is_dir():
        return None
    for path in sorted(root.glob("handoff-*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            # Unreadable lifecycle evidence is not safe to ignore.
            return path.stem
        status = str(payload.get("status") or "").strip().casefold()
        if status not in _TERMINAL_HANDOFF_STATUSES:
            return str(payload.get("handoff_id") or path.stem)
    return None


@router.post("/models/baseline/from-trainer")
def adopt_baseline_from_trainer(
    body: miirag_trainer_bridge.AdoptTrainerRunPayload,
) -> dict:
    _ensure_dataset_binding()
    return miirag_trainer_bridge.adopt_baseline_from_trainer(body)


@router.post("/adaptation/prepare")
def prepare_trainer_adaptation(
    body: miirag_trainer_bridge.PrepareAdaptationPayload,
) -> dict:
    """Bind the active Setup dataset before freezing feedback for Trainer.

    The legacy bridge still resolves the dataset through project configuration.
    Persisting the already-loaded Setup dataset here preserves that bridge contract
    while making the Human Loop flow continuous from review to V1 preparation.
    """

    _ensure_dataset_binding()
    return miirag_trainer_bridge.prepare_trainer_adaptation(body)


@router.post("/models/baseline/replace-from-trainer")
def replace_baseline_from_trainer(
    body: miirag_trainer_bridge.AdoptTrainerRunPayload,
) -> dict:
    """Replace V0 with another verified Trainer run without splitting campaign provenance."""

    dataset = _ensure_dataset_binding()
    service = miirag_trainer_bridge._service(dataset)
    current = service.model_registry.active("yolo-segmentation")
    if current is None:
        raise HTTPException(
            status_code=409,
            detail="No active Human Loop baseline exists. Use the normal V0 adoption action first.",
        )

    handoff_id = _pending_handoff(service)
    if handoff_id:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Baseline replacement is blocked while Trainer handoff {handoff_id} is unresolved. "
                "Finish or cancel the current Human Loop cycle first."
            ),
        )
    if any(entry.status is ModelVersionStatus.CANDIDATE for entry in service.model_registry.versions()):
        raise HTTPException(
            status_code=409,
            detail="Baseline replacement is blocked while a candidate awaits evaluation or a decision.",
        )

    run, report, checkpoint = miirag_trainer_bridge._verified_training_run(body.run_id)
    registered = miirag_trainer_bridge._registered_trainer_runs(service).get(body.run_id)
    if registered:
        raise HTTPException(
            status_code=409,
            detail=f"Trainer run '{body.run_id}' is already registered as model '{registered}'.",
        )

    version_id = miirag_trainer_bridge._safe(
        body.version_id or f"trainer-{body.run_id[-8:]}-v0",
        "trainer-v0",
    )
    managed_checkpoint, digest = miirag_trainer_bridge._materialize_checkpoint(
        service,
        checkpoint,
        version_id,
    )
    adapter = service.adapter_registry.adapter_for("yolo-segmentation")
    entry = ModelVersionEntry(
        version_id=version_id,
        model_family="yolo-segmentation",
        adapter_id=adapter.adapter_id,
        checkpoint_path=str(managed_checkpoint),
        parent_version=None,
        created_at=datetime.now(timezone.utc),
        status=ModelVersionStatus.CANDIDATE,
        metrics=miirag_trainer_bridge._float_metrics(run, report),
        metadata={
            "baseline": True,
            "role": "baseline",
            "training_owner": "standalone-trainer",
            "trainer_run_id": body.run_id,
            "trainer_snapshot_id": run.get("snapshot_id"),
            "trainer_model_family_id": run.get("model_family_id"),
            "model_size": miirag_trainer_bridge._model_size(run),
            "training_parameters": dict(run.get("parameters") or {}),
            "checkpoint_sha256": digest,
            "trainer_artifact_source": str(checkpoint),
            "source": "trainer-baseline-replacement",
            "replaces_baseline": current.version_id,
        },
    )
    try:
        replaced = service.replace_active_baseline(entry)
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return replaced.to_dict()

"""Safe contract between MIIRAG Human Loop and the standalone Trainer.

MIIRAG never executes model training here. It prepares feedback/lineage, makes
an integrity-addressed parent checkpoint available to Trainer, and adopts only
completed Trainer runs whose artifacts have been verified by Trainer itself.
Adopted checkpoints are copied into the dataset-scoped MIIRAG workspace before
registration so inference, rollback and dataset isolation share one trust boundary.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
from statistics import median
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core.miirag.campaigns import ReviewCampaignStore
from core.miirag.lifecycle import ModelVersionEntry, ModelVersionStatus
from core.miirag.project_adaptation import prepare_configured_adaptation
from core.miirag.feedback_dataset_multisource import (
    FeedbackLabelResolutionRequired,
    feedback_label_resolution_path,
)
from core.miirag.project_config import resolve_project_config
from core.miirag.project_training import baseline_split_path
from core.miirag.splits import (
    DatasetSplitConfig,
    DatasetSplitManifest,
    save_split_manifest,
    split_manifest_digest,
)
from core.miirag.review_session import complete_review_session
from core.miirag.service import HumanLoopService
from core.miirag.trainer_baseline_evidence import ensure_trainer_baseline_evidence
from core.miirag.workspace_lock import shared_workspace_lock
from core.models.weights import get_weights_dir
from core.io.data_loader import load_images
from core.trainer.frozen_split import (
    FROZEN_MANIFEST_SPLIT,
    discover_frozen_split_manifest,
)
from core.trainer.readiness import SOURCE_DATASET, normalize_rel_path, stable_image_id
from core.trainer.checkpoints import CheckpointReferenceError
from core.trainer.segmentation_checkpoints import (
    SEGMENTATION_FAMILY_ID,
    install_miirag_parent_checkpoint,
)
from core.trainer.local_execution import COMPLETED, REAL_EXECUTION_MODE, LocalExecutionError
from . import trainer_task_dispatch


router = APIRouter(prefix="/api/miirag", tags=["miirag-trainer-bridge"])
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


class AdoptTrainerRunPayload(BaseModel):
    run_id: str
    version_id: str | None = None


class PrepareAdaptationPayload(BaseModel):
    candidate_version: str | None = None
    batch_id: str | None = None


class AdoptCandidatePayload(BaseModel):
    run_id: str
    handoff_id: str


class ResolveFeedbackLabelPayload(BaseModel):
    polygon_index: int
    class_name: str


def _safe(value: str, fallback: str) -> str:
    cleaned = _SAFE.sub("-", str(value or "").strip()).strip("-._")
    return cleaned or fallback


def _configured_dataset() -> Path:
    config = resolve_project_config()
    raw = str(dict(config.get("dataset") or {}).get("path", "") or "").strip()
    if not raw:
        raise HTTPException(status_code=409, detail="No MIIRAG dataset is configured.")
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        raise HTTPException(status_code=409, detail="The configured MIIRAG dataset is unavailable.")
    return path


def _service(dataset: Path | None = None) -> HumanLoopService:
    root = dataset or _configured_dataset()
    return HumanLoopService(root / "output" / "miirag")


def _run_service():
    trainer_task_dispatch.initialize_task_aware_services()
    return trainer_task_dispatch._task_run_service()


def _verified_training_run(run_id: str) -> tuple[dict[str, Any], dict[str, Any], Path]:
    service = _run_service()
    try:
        run = service.registry.get_run(run_id)
    except LocalExecutionError as exc:
        raise HTTPException(status_code=404, detail=exc.safe_message) from exc
    if run.get("status") != COMPLETED:
        raise HTTPException(status_code=409, detail="Only a completed Trainer run can be adopted by MIIRAG.")
    if run.get("execution_mode") != REAL_EXECUTION_MODE:
        raise HTTPException(status_code=409, detail="The selected Trainer run did not perform real model training.")
    if run.get("model_family_id") != SEGMENTATION_FAMILY_ID:
        raise HTTPException(status_code=409, detail="MIIRAG currently adopts YOLO11 Segmentation Trainer runs only.")
    attempt_id = str(run.get("current_attempt_id") or "")
    if not attempt_id:
        raise HTTPException(status_code=409, detail="The completed Trainer run has no verified attempt.")
    try:
        verified = service.verify_artifacts(run_id, attempt_id)
        artifact_root = service._attempt_dir(run_id, attempt_id) / "artifacts"
        checkpoint = artifact_root / "checkpoints" / "best.pt"
        if not checkpoint.is_file():
            checkpoint = artifact_root / "checkpoints" / "last.pt"
        if not checkpoint.is_file() or checkpoint.stat().st_size <= 0:
            raise LocalExecutionError("TRAINER_CHECKPOINT_MISSING", "The verified Trainer checkpoint is unavailable.")
    except LocalExecutionError as exc:
        raise HTTPException(status_code=409, detail=exc.safe_message) from exc
    return run, dict(verified.get("report") or {}), checkpoint.resolve()


def _trainer_snapshot_split_manifest(
    dataset: Path,
    entry: ModelVersionEntry,
    *,
    config: dict[str, Any] | None = None,
) -> Path:
    """Recover the exact Trainer V0 train/validation membership when legacy MIIRAG split evidence is missing.

    Older Trainer-adopted baselines could persist a source_split_manifest path
    that was never materialized. The immutable Trainer snapshot still carries
    the exact stable candidate IDs used for train/validation. Reconstruct a
    dataset-relative MIIRAG manifest from those IDs rather than generating a new
    random split after training.
    """

    resolved_config = dict(config or resolve_project_config())
    service = _service(dataset)
    raw = str(entry.metadata.get("source_split_manifest") or "").strip()
    configured = baseline_split_path(resolved_config, dataset)

    if raw:
        target = Path(raw).expanduser().resolve(strict=False)
    else:
        target = configured

    # Never repair an arbitrary external path. When the historical target is
    # outside the dataset-scoped MIIRAG workspace, use the canonical local path.
    workspace = service.root.resolve()
    try:
        target.relative_to(workspace)
    except ValueError:
        target = workspace / "baseline_split.json"

    if target.is_file():
        return target

    snapshot_id = str(entry.metadata.get("trainer_snapshot_id") or "").strip()
    if not snapshot_id:
        raise FileNotFoundError(
            f"Frozen baseline split does not exist: {target}. "
            "The Trainer-adopted baseline also has no snapshot identity for safe recovery."
        )

    trainer = _run_service()
    snapshot = trainer.snapshot_registry.get_internal(snapshot_id)
    if not snapshot or str(snapshot.get("state") or "").upper() != "READY":
        raise FileNotFoundError(
            f"Frozen baseline split does not exist: {target}. "
            f"Trainer snapshot '{snapshot_id}' is unavailable for safe recovery."
        )

    specification = dict(snapshot.get("finalized_specification") or {})
    train_ids = [str(value) for value in specification.get("train_candidate_ids") or []]
    validation_ids = [
        str(value) for value in specification.get("validation_candidate_ids") or []
    ]
    if not train_ids or not validation_ids:
        raise ValueError(
            f"Trainer snapshot '{snapshot_id}' does not contain frozen train/validation membership."
        )
    if set(train_ids) & set(validation_ids):
        raise ValueError(
            f"Trainer snapshot '{snapshot_id}' has overlapping train/validation membership."
        )

    images = [normalize_rel_path(str(value)) for value in load_images(str(dataset))]
    by_stable = {stable_image_id(rel): rel for rel in images}
    missing = sorted(
        value
        for value in {*train_ids, *validation_ids}
        if value not in by_stable
    )
    if missing:
        raise ValueError(
            "The current dataset no longer matches the Trainer V0 snapshot; "
            f"{len(missing)} frozen image identities cannot be resolved."
        )

    train = tuple(by_stable[value] for value in train_ids)
    validation = tuple(by_stable[value] for value in validation_ids)
    used = set(train) | set(validation)
    held_out = tuple(rel for rel in images if rel not in used)

    source_digest = hashlib.sha256(
        "\n".join(sorted(images)).encode("utf-8")
    ).hexdigest()

    total = len(images)
    if held_out:
        split_config = DatasetSplitConfig(
            train_fraction=len(train) / total,
            validation_fraction=len(validation) / total,
            test_fraction=len(held_out) / total,
            seed=int(dict(entry.metadata.get("training_parameters") or {}).get("seed", 42) or 42),
        )
    else:
        # The Trainer run may have consumed the full dataset. In that case the
        # recovered manifest is explicitly evaluation-only: it preserves the
        # exact validation membership but does not invent an untouched test set.
        split_config = DatasetSplitConfig()

    manifest = DatasetSplitManifest(
        created_at=entry.created_at,
        source_digest=source_digest,
        source_count=len(images),
        config=split_config,
        train=train,
        validation=validation,
        test=held_out,
        evaluation_only=not bool(held_out),
    )
    manifest.verify_source(images)
    save_split_manifest(target, manifest, overwrite=False)
    recovered_digest = split_manifest_digest(manifest)

    # Any evidence created against a now-missing legacy split must not be
    # silently reused with the recovered Trainer snapshot membership. Preserve
    # the old files for audit and force clean regeneration on the authoritative
    # recovered split.
    training_dir = service.root / "training" / entry.version_id
    for filename in ("miirag_baseline_report.json", "miirag_mask_metrics.json"):
        evidence_path = training_dir / filename
        if not evidence_path.is_file():
            continue
        try:
            payload = json.loads(evidence_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            payload = {}
        evidence_digest = str(
            payload.get("source_split_manifest_digest") or ""
        ).strip() if isinstance(payload, dict) else ""
        if evidence_digest and evidence_digest == recovered_digest:
            continue
        archive = evidence_path.with_name(
            f"{evidence_path.stem}.pre_snapshot_split_recovery{evidence_path.suffix}"
        )
        if archive.exists():
            archive.unlink()
        evidence_path.replace(archive)

    service.model_registry.update_metadata(
        entry.version_id,
        {
            "source_split_manifest": str(target),
            "source_split_digest": manifest.source_digest,
            "source_split_manifest_digest": recovered_digest,
            "train_count": len(train),
            "validation_count": len(validation),
            "test_count": len(held_out),
            "split_recovered_from_trainer_snapshot": True,
        },
    )

    provenance = {
        "schema_version": 1,
        "recovered_at": datetime.now(timezone.utc).isoformat(),
        "source": "trainer-snapshot-recovery",
        "model_version": entry.version_id,
        "trainer_run_id": entry.metadata.get("trainer_run_id"),
        "trainer_snapshot_id": snapshot_id,
        "target_manifest": str(target),
        "train_count": len(train),
        "validation_count": len(validation),
        "held_out_count": len(held_out),
        "evaluation_only": not bool(held_out),
        "note": (
            "Recovered from immutable Trainer snapshot membership. "
            "No new random split was generated after training."
        ),
    }
    recovery_path = service.root / "training" / entry.version_id / "split_recovery.json"
    recovery_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = recovery_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(recovery_path)
    return target


def repair_trainer_baseline_split_for_evaluation(candidate_version: str | None = None) -> Path | None:
    """Repair a missing legacy Trainer-adopted baseline split before V1 evaluation."""

    dataset = _configured_dataset()
    service = _service(dataset)
    candidate = (
        service.model_registry.get(candidate_version)
        if candidate_version
        else next(
            (
                entry
                for entry in service.model_registry.versions()
                if entry.status is ModelVersionStatus.CANDIDATE
            ),
            None,
        )
    )
    if candidate is None or not candidate.parent_version:
        return None
    parent = service.model_registry.get(candidate.parent_version)
    if str(parent.metadata.get("training_owner") or "") != "standalone-trainer":
        return None

    raw = str(parent.metadata.get("source_split_manifest") or "").strip()
    if raw and Path(raw).expanduser().resolve(strict=False).is_file():
        return Path(raw).expanduser().resolve()

    return _trainer_snapshot_split_manifest(
        dataset,
        parent,
        config=dict(resolve_project_config()),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _materialize_checkpoint(service: HumanLoopService, source: Path, version_id: str) -> tuple[Path, str]:
    """Copy a verified Trainer artifact into dataset-scoped MIIRAG model storage."""
    source = source.expanduser().resolve()
    if not source.is_file() or source.stat().st_size <= 0:
        raise HTTPException(status_code=409, detail="The verified Trainer checkpoint is unavailable.")
    source_digest = _sha256(source)
    destination = service.root / "models" / _safe(version_id, "model") / "weights" / "best.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.is_file() and _sha256(destination) == source_digest:
            return destination.resolve(), source_digest
        raise HTTPException(status_code=409, detail="A different checkpoint already exists for this MIIRAG model version.")
    temporary = destination.with_suffix(".pt.tmp")
    try:
        shutil.copy2(source, temporary)
        if _sha256(temporary) != source_digest:
            raise OSError("Checkpoint digest changed while materializing the MIIRAG model artifact.")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination.resolve(), source_digest


def _float_metrics(run: dict[str, Any], report: dict[str, Any]) -> dict[str, float]:
    merged: dict[str, Any] = {}
    for candidate in (
        run.get("latest_metrics"),
        report.get("final_metrics"),
        report.get("best_validation_result"),
        report.get("best_metrics"),
    ):
        if isinstance(candidate, dict):
            merged.update(candidate)
    output: dict[str, float] = {}
    for key, value in merged.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            output[str(key)] = float(value)
    best = run.get("best_metric")
    if isinstance(best, (int, float)):
        output.setdefault("best_metric", float(best))
    return output


def _model_size(run: dict[str, Any]) -> str:
    parameters = dict(run.get("parameters") or {})
    value = str(parameters.get("model_size", "nano") or "nano").casefold()
    return value if value in {"nano", "small", "medium"} else "nano"


def _trainer_run_summary(run: dict[str, Any], registered: dict[str, str]) -> dict[str, Any]:
    parameters = dict(run.get("parameters") or {})
    return {
        "run_id": run.get("run_id"),
        "display_name": run.get("display_name"),
        "snapshot_id": run.get("snapshot_id"),
        "status": run.get("status"),
        "completed_at": run.get("completed_at"),
        "model_family_id": run.get("model_family_id"),
        "model_size": parameters.get("model_size"),
        "epochs": parameters.get("epochs"),
        "image_size": parameters.get("image_size"),
        "batch_size": parameters.get("batch_size"),
        "device": parameters.get("device"),
        "best_metric": run.get("best_metric"),
        "checkpoint_state": run.get("checkpoint_state"),
        "registered_version": registered.get(str(run.get("run_id") or "")),
    }


def _feedback_training_contract(training_dataset: Path) -> dict[str, Any]:
    """Freeze the exact Trainer membership expected from one Human Loop batch."""
    images = [str(value) for value in load_images(str(training_dataset))]
    manifest = discover_frozen_split_manifest(training_dataset, images)
    if manifest is None or manifest.source_kind != "trainer_native":
        raise ValueError(
            "The prepared Human Loop feedback dataset is missing its authoritative Trainer split."
        )
    train_ids = [stable_image_id(value) for value in manifest.train]
    validation_ids = [stable_image_id(value) for value in manifest.validation]
    confirmed_empty_ids = [stable_image_id(value) for value in manifest.confirmed_empty]
    if not train_ids or not validation_ids:
        raise ValueError("The Human Loop Trainer split must contain train and validation images.")
    return {
        "manifest_digest": manifest.manifest_digest,
        "source_digest": manifest.source_digest,
        "source_count": manifest.source_count,
        "train_candidate_ids": train_ids,
        "validation_candidate_ids": validation_ids,
        "confirmed_empty_candidate_ids": confirmed_empty_ids,
    }


def _verify_candidate_training_contract(
    run: dict[str, Any],
    handoff: dict[str, Any],
) -> None:
    """Reject a V1 run unless its immutable Trainer snapshot matches the handoff."""
    expected = dict(handoff.get("trainer_feedback_contract") or {})
    if not expected:
        raise HTTPException(
            status_code=409,
            detail="This Human Loop hand-off has no frozen Trainer membership contract.",
        )

    snapshot_id = str(run.get("snapshot_id") or "").strip()
    if not snapshot_id:
        raise HTTPException(status_code=409, detail="The completed Trainer run has no snapshot identity.")
    run_service = _run_service()
    snapshot = run_service.snapshot_registry.get_internal(snapshot_id)
    if not snapshot or str(snapshot.get("state") or "") != "READY":
        raise HTTPException(
            status_code=409,
            detail="The completed Trainer run is not bound to a READY immutable snapshot.",
        )
    run_spec_digest = str(run.get("snapshot_specification_digest") or "")
    snapshot_spec_digest = str(snapshot.get("specification_digest") or "")
    specification = dict(snapshot.get("finalized_specification") or {})
    frozen_spec_digest = str(
        dict(specification.get("integrity") or {}).get("specification_digest") or ""
    )
    if (
        not run_spec_digest
        or run_spec_digest != snapshot_spec_digest
        or run_spec_digest != frozen_spec_digest
    ):
        raise HTTPException(
            status_code=409,
            detail="The Trainer run and immutable snapshot specification do not match.",
        )

    if str(specification.get("annotation_source") or "") != SOURCE_DATASET:
        raise HTTPException(
            status_code=409,
            detail="Human Loop V1 training must use the frozen feedback Source Dataset.",
        )
    split_policy = dict(specification.get("split_policy") or {})
    authoritative = dict(split_policy.get("authoritative_manifest") or {})
    if str(split_policy.get("policy") or "") != FROZEN_MANIFEST_SPLIT:
        raise HTTPException(
            status_code=409,
            detail="The Trainer run did not preserve the frozen Human Loop feedback split.",
        )
    if str(authoritative.get("manifest_digest") or "") != str(expected.get("manifest_digest") or ""):
        raise HTTPException(
            status_code=409,
            detail="The Trainer snapshot belongs to a different frozen Human Loop split.",
        )
    try:
        actual_source_count = int(authoritative.get("source_count") or 0)
        expected_source_count = int(expected.get("source_count") or 0)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=409,
            detail="The Trainer snapshot source inventory metadata is invalid.",
        ) from exc
    if (
        str(authoritative.get("source_digest") or "") != str(expected.get("source_digest") or "")
        or actual_source_count != expected_source_count
    ):
        raise HTTPException(
            status_code=409,
            detail="The Trainer snapshot source inventory differs from the frozen Human Loop batch.",
        )

    actual_train = [str(value) for value in specification.get("train_candidate_ids") or []]
    actual_validation = [
        str(value) for value in specification.get("validation_candidate_ids") or []
    ]
    expected_train = [str(value) for value in expected.get("train_candidate_ids") or []]
    expected_validation = [
        str(value) for value in expected.get("validation_candidate_ids") or []
    ]
    if actual_train != expected_train or actual_validation != expected_validation:
        raise HTTPException(
            status_code=409,
            detail="The Trainer run train/validation membership differs from the frozen Human Loop batch.",
        )

    expected_included = set(expected_train) | set(expected_validation)
    actual_included = {
        str(value) for value in specification.get("included_candidate_ids") or []
    }
    if actual_included != expected_included:
        raise HTTPException(
            status_code=409,
            detail="The Trainer snapshot contains images outside the frozen Human Loop batch.",
        )

    expected_negative_ids = sorted(
        str(value) for value in expected.get("confirmed_empty_candidate_ids") or []
    )
    actual_negative_ids = sorted(
        str(value) for value in specification.get("confirmed_empty_candidate_ids") or []
    )
    if actual_negative_ids != expected_negative_ids:
        raise HTTPException(
            status_code=409,
            detail="The Trainer snapshot confirmed-empty membership differs from the frozen Human Loop batch.",
        )
    expected_negative_count = len(expected_negative_ids)
    actual_negative_count = int(
        dict(specification.get("representation_summary") or {}).get(
            "confirmed_empty_count", 0
        )
        or 0
    )
    if actual_negative_count != expected_negative_count:
        raise HTTPException(
            status_code=409,
            detail="The Trainer snapshot does not preserve all frozen Human Loop negative examples.",
        )


def _registered_trainer_runs(service: HumanLoopService) -> dict[str, str]:
    output: dict[str, str] = {}
    for entry in service.model_registry.versions():
        run_id = str(entry.metadata.get("trainer_run_id", "") or "")
        if run_id:
            output[run_id] = entry.version_id
    return output


@router.get("/trainer-runs")
def list_trainer_runs() -> dict[str, Any]:
    human = _service()
    registered = _registered_trainer_runs(human)
    service = _run_service()
    service.reconcile_all()
    runs = [
        run for run in service.registry.list_runs([COMPLETED])
        if run.get("execution_mode") == REAL_EXECUTION_MODE
        and run.get("model_family_id") == SEGMENTATION_FAMILY_ID
    ]
    return {"runs": [_trainer_run_summary(run, registered) for run in runs]}


@router.post("/models/baseline/from-trainer")
def adopt_baseline_from_trainer(body: AdoptTrainerRunPayload) -> dict[str, Any]:
    service = _service()
    if service.model_registry.active("yolo-segmentation") is not None:
        raise HTTPException(status_code=409, detail="A MIIRAG baseline is already active. Resolve that lifecycle before adopting another baseline.")
    run, report, checkpoint = _verified_training_run(body.run_id)
    existing = _registered_trainer_runs(service).get(body.run_id)
    if existing:
        return service.model_registry.get(existing).to_dict()
    version_id = _safe(body.version_id or f"trainer-{body.run_id[-8:]}-v0", "trainer-v0")
    managed_checkpoint, digest = _materialize_checkpoint(service, checkpoint, version_id)
    adapter = service.adapter_registry.adapter_for("yolo-segmentation")
    entry = ModelVersionEntry(
        version_id=version_id,
        model_family="yolo-segmentation",
        adapter_id=adapter.adapter_id,
        checkpoint_path=str(managed_checkpoint),
        parent_version=None,
        created_at=datetime.now(timezone.utc),
        status=ModelVersionStatus.ACTIVE,
        metrics=_float_metrics(run, report),
        metadata={
            "baseline": True,
            "role": "baseline",
            "training_owner": "standalone-trainer",
            "trainer_run_id": body.run_id,
            "trainer_snapshot_id": run.get("snapshot_id"),
            "trainer_model_family_id": run.get("model_family_id"),
            "model_size": _model_size(run),
            "training_parameters": dict(run.get("parameters") or {}),
            "checkpoint_sha256": digest,
            "trainer_artifact_source": str(checkpoint),
            "source": "trainer-adoption",
        },
    )
    try:
        dataset = _configured_dataset()
        adoption_config = dict(resolve_project_config())
        configured_split = baseline_split_path(adoption_config, dataset)
        if not configured_split.is_file():
            recovered_split = _trainer_snapshot_split_manifest(
                dataset,
                entry,
                config=adoption_config,
            )
            entry = replace(
                entry,
                metadata={
                    **dict(entry.metadata),
                    "source_split_manifest": str(recovered_split),
                },
            )
        evidence = ensure_trainer_baseline_evidence(
            dataset,
            entry,
            config=adoption_config,
            evaluate_masks=False,
        )
        entry = replace(
            entry,
            metadata={
                **dict(entry.metadata),
                "baseline_report": evidence["baseline_report"],
                "mask_metrics_report": evidence["mask_metrics"],
                "source_split_digest": evidence["source_split_digest"],
                "source_split_manifest": evidence["source_split_manifest"],
                "source_split_manifest_digest": evidence["source_split_manifest_digest"],
                "train_count": evidence["train_count"],
                "validation_count": evidence["validation_count"],
                "test_count": evidence["test_count"],
            },
        )
        service.model_registry.register(entry)
    except (ValueError, OSError, FileNotFoundError, NotADirectoryError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return entry.to_dict()


@router.post("/feedback/{model_version}/{feedback_session_id}/resolve-label")
def resolve_frozen_feedback_label(
    model_version: str,
    feedback_session_id: str,
    body: ResolveFeedbackLabelPayload,
) -> dict[str, Any]:
    """Persist an explicit class choice without mutating append-only feedback history."""

    dataset = _configured_dataset()
    service = _service(dataset)
    records = [
        record
        for record in service.feedback_store.records(model_version)
        if record.feedback_session_id == feedback_session_id
    ]
    if len(records) != 1:
        raise HTTPException(status_code=404, detail="The frozen feedback record was not found.")
    record = records[0]
    if body.polygon_index < 0:
        raise HTTPException(status_code=422, detail="polygon_index must be non-negative.")

    annotation = dict(record.training_annotation)
    polygons = list(annotation.get("polygons") or [])
    if body.polygon_index >= len(polygons):
        raise HTTPException(status_code=422, detail="The requested feedback polygon does not exist.")

    frozen = any(
        feedback_session_id in batch.feedback_session_ids
        for batch in service.feedback_store.frozen_batches(model_version)
    )
    if not frozen:
        raise HTTPException(
            status_code=409,
            detail="Class resolution is only allowed for feedback already frozen into an adaptation batch.",
        )

    # Resolve classes exactly the same way adaptation preparation does.
    # The project profile may still carry a generic/default class such as
    # "target", while the active Human Loop campaign freezes the real dataset
    # taxonomy used by the materializer and shown in the UI.
    config = resolve_project_config()
    profile = dict(config.get("dataset_profile") or {})
    class_names = [
        str(value).strip()
        for value in (profile.get("class_names") or [])
        if str(value).strip()
    ]
    campaign = ReviewCampaignStore(service.root).active()
    if (
        campaign is not None
        and campaign.campaign_id == record.campaign_id
        and campaign.model_version == model_version
    ):
        class_names = [str(value) for value in campaign.class_names]
    lookup = {value.casefold(): value for value in class_names}
    selected = lookup.get(str(body.class_name or "").strip().casefold())
    if selected is None:
        raise HTTPException(
            status_code=422,
            detail={"code": "INVALID_FEEDBACK_CLASS", "class_names": class_names},
        )

    path = feedback_label_resolution_path(service.feedback_store, feedback_session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "feedback_session_id": feedback_session_id,
        "model_version": model_version,
        "image_id": record.image_id,
        "polygon_labels": {},
    }
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                payload.update(existing)
        except (OSError, json.JSONDecodeError):
            pass
    labels = dict(payload.get("polygon_labels") or {})
    labels[str(body.polygon_index)] = selected
    payload.update(
        {
            "feedback_session_id": feedback_session_id,
            "model_version": model_version,
            "image_id": record.image_id,
            "polygon_labels": labels,
            "resolved_at": datetime.now(timezone.utc).isoformat(),
            "resolved_by": "local_user",
        }
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return {
        "feedback_session_id": feedback_session_id,
        "image_id": record.image_id,
        "polygon_index": body.polygon_index,
        "class_name": selected,
        "resolution_path": str(path),
    }


@router.post("/adaptation/prepare")
def prepare_trainer_adaptation(body: PrepareAdaptationPayload) -> dict[str, Any]:
    """Prepare and persist a Trainer handoff as one serialized workspace transition."""

    dataset = _configured_dataset()
    service = _service(dataset)
    # The public preparation helper uses the same process-wide RLock internally.
    # Acquiring it here deliberately extends that transition boundary through
    # checkpoint installation, durable handoff persistence, and review closure.
    with shared_workspace_lock(service.root):
        try:
            prepared = prepare_configured_adaptation(
                candidate_version=body.candidate_version,
                batch_id=body.batch_id,
            )
            active = service.model_registry.get(prepared.parent_version)
            model_size = str(active.metadata.get("model_size", "nano") or "nano").casefold()
            if model_size not in {"nano", "small", "medium"}:
                model_size = "nano"
            parent_reference = install_miirag_parent_checkpoint(
                weights_root=get_weights_dir(), source_path=prepared.parent_checkpoint, model_size=model_size,
            )
            trainer_feedback_contract = _feedback_training_contract(
                Path(prepared.feedback_dataset)
            )
        except FeedbackLabelResolutionRequired as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "FEEDBACK_LABEL_REQUIRED",
                    "message": str(exc),
                    "feedback_session_id": exc.feedback_session_id,
                    "image_id": exc.image_id,
                    "polygon_index": exc.polygon_index,
                    "class_names": list(exc.class_names),
                },
            ) from exc
        except (ValueError, FileNotFoundError, NotADirectoryError, CheckpointReferenceError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        handoff_id = f"handoff-{uuid4().hex[:12]}"
        handoff = {
            "schema_version": 1,
            "handoff_id": handoff_id,
            "purpose": "human-loop-adaptation",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_dataset_path": str(dataset),
            "training_dataset_path": str(prepared.feedback_dataset),
            "parent_version": prepared.parent_version,
            "parent_checkpoint_registry_id": parent_reference.registry_id,
            "parent_checkpoint_sha256": parent_reference.sha256,
            "model_family_id": SEGMENTATION_FAMILY_ID,
            "model_size": model_size,
            "candidate_version": prepared.candidate_version,
            "batch_id": prepared.batch_id,
            "train_count": prepared.train_count,
            "validation_count": prepared.validation_count,
            "feedback_outcomes": prepared.feedback_outcomes,
            "feedback_signal_contract": dict(
                getattr(prepared, "feedback_signal_contract", {}) or {}
            ),
            "trainer_feedback_contract": trainer_feedback_contract,
            "experiment_snapshot": str(prepared.experiment_snapshot),
            "feedback_split": str(prepared.feedback_split),
            "status": "prepared",
        }
        handoff_dir = service.root / "trainer_handoffs"
        handoff_dir.mkdir(parents=True, exist_ok=True)
        path = handoff_dir / f"{handoff_id}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(handoff, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)
        # Only close the active review after the frozen feedback batch and Trainer
        # handoff are durable. A failure above therefore leaves the review resumable.
        complete_review_session(service.root, reason="feedback-batch-frozen")
        return handoff


def _load_handoff(handoff_id: str) -> tuple[dict[str, Any], HumanLoopService]:
    safe_id = _safe(handoff_id, "invalid")
    service = _service(_configured_dataset())
    path = service.root / "trainer_handoffs" / f"{safe_id}.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The Human Loop Trainer hand-off was not found.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=409, detail="The Human Loop Trainer hand-off is unreadable.") from exc
    if payload.get("handoff_id") != handoff_id:
        raise HTTPException(status_code=409, detail="The Human Loop Trainer hand-off identity is invalid.")
    return payload, service


@router.post("/models/candidate/from-trainer")
def adopt_candidate_from_trainer(body: AdoptCandidatePayload) -> dict[str, Any]:
    handoff, service = _load_handoff(body.handoff_id)
    active = service.model_registry.active("yolo-segmentation")
    if active is None or active.version_id != handoff.get("parent_version"):
        raise HTTPException(status_code=409, detail="The active MIIRAG model changed after this adaptation hand-off was prepared.")
    run, report, checkpoint = _verified_training_run(body.run_id)
    if run.get("checkpoint_reference_id") != handoff.get("parent_checkpoint_registry_id"):
        raise HTTPException(status_code=409, detail="This Trainer run was not initialized from the exact MIIRAG parent checkpoint frozen in the hand-off.")
    _verify_candidate_training_contract(run, handoff)
    existing = _registered_trainer_runs(service).get(body.run_id)
    if existing:
        return service.model_registry.get(existing).to_dict()
    version_id = _safe(str(handoff.get("candidate_version") or ""), f"{active.version_id}-adapt")
    managed_checkpoint, digest = _materialize_checkpoint(service, checkpoint, version_id)
    adapter = service.adapter_registry.adapter_for("yolo-segmentation")
    entry = ModelVersionEntry(
        version_id=version_id,
        model_family="yolo-segmentation",
        adapter_id=adapter.adapter_id,
        checkpoint_path=str(managed_checkpoint),
        parent_version=active.version_id,
        created_at=datetime.now(timezone.utc),
        status=ModelVersionStatus.CANDIDATE,
        metrics=_float_metrics(run, report),
        metadata={
            "baseline": False,
            "role": "candidate",
            "training_owner": "standalone-trainer",
            "trainer_run_id": body.run_id,
            "trainer_snapshot_id": run.get("snapshot_id"),
            "training_parameters": dict(run.get("parameters") or {}),
            "model_size": _model_size(run),
            "checkpoint_sha256": digest,
            "trainer_artifact_source": str(checkpoint),
            "feedback_batch_id": handoff.get("batch_id"),
            "experiment_snapshot": handoff.get("experiment_snapshot"),
            "feedback_split": handoff.get("feedback_split"),
            "feedback_outcomes": handoff.get("feedback_outcomes"),
            "trainer_feedback_contract": dict(
                handoff.get("trainer_feedback_contract") or {}
            ),
            "trainer_snapshot_specification_digest": run.get(
                "snapshot_specification_digest"
            ),
            "handoff_id": body.handoff_id,
        },
    )
    try:
        service.model_registry.register(entry)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    handoff["status"] = "candidate_registered"
    handoff["trainer_run_id"] = body.run_id
    handoff["candidate_registered_at"] = datetime.now(timezone.utc).isoformat()
    path = service.root / "trainer_handoffs" / f"{body.handoff_id}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(handoff, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return entry.to_dict()


@router.get("/feedback/{model_version}/analytics")
def feedback_analytics(model_version: str) -> dict[str, Any]:
    service = _service()
    records = service.feedback_store.records(model_version)
    outcomes = {"accepted": 0, "corrected": 0, "redrawn": 0, "rejected": 0}
    durations: list[float] = []
    edits: list[int] = []
    rounds: list[int] = []
    recent: list[dict[str, Any]] = []
    config = service.load_config()
    for record in records:
        outcomes[record.outcome.value] = outcomes.get(record.outcome.value, 0) + 1
        durations.append(record.duration_seconds)
        if record.edit_count is not None:
            edits.append(record.edit_count)
        if record.interaction_rounds is not None:
            rounds.append(record.interaction_rounds)
        recent.append({
            "feedback_session_id": record.feedback_session_id,
            "image_id": record.image_id,
            "outcome": record.outcome.value,
            "duration_seconds": record.duration_seconds,
            "edit_count": record.edit_count,
            "interaction_rounds": record.interaction_rounds,
            "eligible_for_supervised_batch": record.is_training_eligible(config),
            "completed_at": record.completed_at.isoformat(),
        })
    total = len(records)
    def ratio(name: str) -> float:
        return outcomes.get(name, 0) / total if total else 0.0
    return {
        "model_version": model_version,
        "total_records": total,
        "outcomes": outcomes,
        "rates": {
            "acceptance_rate": ratio("accepted"),
            "correction_rate": ratio("corrected"),
            "redraw_rate": ratio("redrawn"),
            "rejection_rate": ratio("rejected"),
        },
        "effort": {
            "mean_duration_seconds": sum(durations) / len(durations) if durations else None,
            "median_duration_seconds": median(durations) if durations else None,
            "mean_edit_count": sum(edits) / len(edits) if edits else None,
            "mean_interaction_rounds": sum(rounds) / len(rounds) if rounds else None,
            "duration_samples": len(durations),
            "edit_count_samples": len(edits),
            "interaction_round_samples": len(rounds),
        },
        "signal_roles": {
            "accepted": "supervised_geometry",
            "corrected": "supervised_geometry_and_correction",
            "redrawn": "supervised_geometry_and_strong_correction",
            "rejected": "negative_preference_error_signal",
        },
        "recent": list(reversed(recent[-50:])),
    }

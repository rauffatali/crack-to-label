"""Task-aware immutable snapshot materialization.

Detection remains delegated byte-for-byte to the proven Phase 1 materializer.
YOLO11 segmentation uses a separate canonical annotation schema that stores
polygon vertices and never derives bounding boxes.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import stat
import threading
import time
from typing import Any, Callable, Mapping

from PIL import Image

from .frozen_split import FROZEN_MANIFEST_SPLIT
from .planning import CONFIRMED_EMPTY, SEGMENTATION_FAMILY_ID, evaluate_candidate
from .readiness import APP_OUTPUT, build_readiness_report, load_approval_manifest, normalize_rel_path
from .segmentation_geometry import SegmentationGeometryError, load_segmentation_objects
from .snapshot_materialization import (
    CANCELLED,
    COPYING_IMAGES,
    FAILED,
    PROMOTING,
    READY,
    REVALIDATING,
    STAGING,
    STAGING_STATE_FILENAME,
    VERIFYING,
    WRITING_ANNOTATIONS,
    WRITING_MANIFESTS,
    SnapshotCancelled,
    SnapshotMaterializationError,
    SnapshotMaterializationService,
    _atomic_write_json,
    _candidate_integrity_map,
    _content_digest,
    _copy_image_verified,
    _is_reparse,
    _safe_remove_staging,
    _safe_source_file,
    _set_read_only,
    canonical_json_bytes,
    contained_path,
    sha256_file,
    utc_now,
    verify_snapshot_directory,
)
from .snapshot_specification import CANONICAL_SERIALIZATION, canonical_digest, detect_original_split, validate_specification_staleness


SEGMENTATION_CANONICAL_ANNOTATION_SCHEMA_VERSION = 2


def _membership_source(split_policy: Mapping[str, Any]) -> str:
    """Describe where immutable split membership came from for provenance."""
    policy = str(split_policy.get("policy") or "")
    if policy == FROZEN_MANIFEST_SPLIT:
        return "frozen_manifest"
    if policy == "respect_existing":
        return "preserved"
    return "generated"


def _canonical_segmentation_annotation(
    *,
    snapshot_image_id: str,
    stable_id: str,
    rel_path: str,
    dataset_root: Path,
    annotation_source: str,
    provenance: str,
    class_labels: list[str],
    class_map: list[Mapping[str, Any]],
) -> tuple[dict[str, Any], str | None, str | None]:
    image_path = _safe_source_file(dataset_root, rel_path)
    try:
        with Image.open(image_path) as image:
            width, height = int(image.width), int(image.height)
    except Exception as exc:
        raise SnapshotMaterializationError(
            "IMAGE_DIMENSIONS_UNAVAILABLE",
            "Image dimensions could not be read for canonical segmentation annotation.",
        ) from exc
    try:
        source_objects, source_format, annotation_path = load_segmentation_objects(
            dataset_root=dataset_root,
            rel_path=rel_path,
            annotation_source=annotation_source,
            provenance=provenance,
            class_labels=class_labels,
            width=width,
            height=height,
        )
    except SegmentationGeometryError as exc:
        raise SnapshotMaterializationError(
            "SEGMENTATION_GEOMETRY_INVALID", str(exc)
        ) from exc

    index_by_name = {
        str(item["name"]): (
            int(item["training_index"]),
            int(item["application_class_id"]),
        )
        for item in class_map
    }
    objects: list[dict[str, Any]] = []
    for source_object in source_objects:
        if source_object.class_name not in index_by_name:
            raise SnapshotMaterializationError(
                "UNRESOLVED_LABEL",
                "A materialized segmentation label is not in the frozen class map.",
            )
        training_index, application_class_id = index_by_name[source_object.class_name]
        polygon = [
            [float(point[0]), float(point[1])]
            for point in source_object.polygon_xy_pixels
        ]
        source_annotation_id = canonical_digest(
            {
                "stable_id": stable_id,
                "source_format": source_format,
                "source_position": source_object.source_position,
                "provenance": source_object.provenance,
                "polygon_xy_pixels": polygon,
            }
        )
        objects.append(
            {
                "class_index": training_index,
                "application_class_id": application_class_id,
                "polygon_xy_pixels": polygon,
                "provenance": source_object.provenance,
                "source_annotation_id": source_annotation_id,
            }
        )
    objects.sort(
        key=lambda item: (
            item["class_index"],
            item["polygon_xy_pixels"],
            item["source_annotation_id"],
        )
    )
    negative = provenance == CONFIRMED_EMPTY
    if negative and objects:
        raise SnapshotMaterializationError(
            "NEGATIVE_ANNOTATION_INVALID",
            "A confirmed-empty segmentation image unexpectedly contains objects.",
        )
    source_digest = sha256_file(annotation_path) if annotation_path is not None else None
    return (
        {
            "schema_version": SEGMENTATION_CANONICAL_ANNOTATION_SCHEMA_VERSION,
            "task": "instance_segmentation",
            "snapshot_image_id": snapshot_image_id,
            "width": width,
            "height": height,
            "negative_example": negative,
            "objects": objects,
        },
        source_format,
        source_digest,
    )


class TaskAwareSnapshotMaterializationService(SnapshotMaterializationService):
    """Preserve the detection path and add a segmentation-specific path."""

    def _run(
        self,
        snapshot_id: str,
        context_provider: Callable[[], Mapping[str, Any]],
        revalidate: Callable[[], Mapping[str, Any]],
        cancel_event: threading.Event,
    ) -> None:
        record = self.registry.get_internal(snapshot_id)
        specification = (record or {}).get("finalized_specification", {})
        if specification.get("model_family_id") != SEGMENTATION_FAMILY_ID:
            return super()._run(
                snapshot_id, context_provider, revalidate, cancel_event
            )
        return self._run_segmentation(
            snapshot_id, context_provider, revalidate, cancel_event
        )

    def _run_segmentation(
        self,
        snapshot_id: str,
        context_provider: Callable[[], Mapping[str, Any]],
        revalidate: Callable[[], Mapping[str, Any]],
        cancel_event: threading.Event,
    ) -> None:
        stage: Path | None = None
        started = time.monotonic()
        timings: dict[str, float] = {}
        try:
            record = self.registry.get_internal(snapshot_id)
            if record is None:
                return
            finalized = record["finalized_specification"]
            self._progress(snapshot_id, started, state=REVALIDATING, current_stage="revalidating")
            phase = time.perf_counter()
            preview = dict(revalidate())
            current_spec = preview.get("specification", {})
            stale, reasons = validate_specification_staleness(finalized, current_spec)
            if stale or preview.get("specification_state") != "valid" or not preview.get("ready_for_materialization"):
                raise SnapshotMaterializationError(
                    "SPECIFICATION_STALE",
                    "The finalized segmentation specification is stale: "
                    + ", ".join(reasons or ("SPECIFICATION_INPUTS_CHANGED",)),
                )
            if cancel_event.is_set():
                raise SnapshotCancelled()
            timings["preflight_revalidation_ms"] = (time.perf_counter() - phase) * 1000

            context = dict(context_provider())
            dataset_root = Path(context["dataset_root"])
            images = list(context["images"])
            class_labels = list(context["class_labels"])
            spec = dict(current_spec)
            estimated = spec.get("estimated_storage", {})
            if not estimated.get("sufficient", False):
                raise SnapshotMaterializationError(
                    "INSUFFICIENT_DISK_SPACE",
                    "Available disk space is below the finalized requirement.",
                )
            self.snapshots_root.mkdir(parents=True, exist_ok=True)
            if _is_reparse(self.snapshots_root):
                raise SnapshotMaterializationError(
                    "REPARSE_POINT_REJECTED",
                    "The approved snapshots root is a reparse point.",
                )
            if not os.access(self.snapshots_root, os.W_OK):
                raise SnapshotMaterializationError(
                    "SNAPSHOT_ROOT_NOT_WRITABLE",
                    "The approved snapshots root is not writable.",
                )
            stage = contained_path(self.snapshots_root, str(record["staging_relative_path"]))
            final = contained_path(self.snapshots_root, snapshot_id)
            if final.exists():
                raise SnapshotMaterializationError(
                    "SNAPSHOT_ID_CONFLICT",
                    "A snapshot directory with this identity already exists.",
                )
            if stage.exists() and not _safe_remove_staging(self.snapshots_root, stage):
                raise SnapshotMaterializationError(
                    "STAGING_CONFLICT",
                    "Matching interrupted staging data could not be cleaned safely.",
                )
            phase = time.perf_counter()
            stage.mkdir(parents=True, exist_ok=False)
            _atomic_write_json(
                stage / STAGING_STATE_FILENAME,
                {
                    "schema_version": 1,
                    "snapshot_id": snapshot_id,
                    "attempt_id": record["attempt_id"],
                    "state": STAGING,
                    "created_at": utc_now(),
                },
            )
            timings["staging_startup_ms"] = (time.perf_counter() - phase) * 1000
            self._progress(snapshot_id, started, state=STAGING, current_stage="staging")

            report = build_readiness_report(
                dataset_root,
                images,
                class_labels,
                annotation_source=str(spec["annotation_source"]),
                page=1,
                page_size=max(1, len(images)),
            )
            inventory = {item.stable_id: item for item in report.items}
            candidate_integrity = _candidate_integrity_map(spec)
            train_ids = set(spec["train_candidate_ids"])
            validation_ids = set(spec["validation_candidate_ids"])
            ordered = [
                ("train", stable_id) for stable_id in sorted(train_ids)
            ] + [
                ("validation", stable_id) for stable_id in sorted(validation_ids)
            ]
            local_rows: list[dict[str, Any]] = []
            source_rows: list[dict[str, Any]] = []
            emitted: list[dict[str, Any]] = []
            completed_bytes = 0
            completed_files = 0
            copy_started = time.perf_counter()

            for split, stable_id in ordered:
                if cancel_event.is_set():
                    raise SnapshotCancelled()
                item = inventory.get(stable_id)
                compatibility = evaluate_candidate(
                    dataset_root,
                    item,
                    stable_id,
                    family_id=SEGMENTATION_FAMILY_ID,
                    class_labels=class_labels,
                )
                if item is None or compatibility.provenance is None:
                    raise SnapshotMaterializationError(
                        "CANDIDATE_CHANGED",
                        "A selected segmentation candidate is no longer materializable.",
                    )
                split_ids = sorted(train_ids if split == "train" else validation_ids)
                local_id = f"{split}-{split_ids.index(stable_id) + 1:06d}"
                source = _safe_source_file(dataset_root, item.rel_path)
                suffix = source.suffix.casefold()
                if not suffix or len(suffix) > 10 or not suffix[1:].isalnum():
                    suffix = ".image"
                image_rel = f"data/{split}/images/{local_id}{suffix}"
                annotation_rel = f"data/{split}/annotations/{local_id}.json"
                expected = candidate_integrity.get(stable_id)
                if expected is None:
                    raise SnapshotMaterializationError(
                        "CANDIDATE_INTEGRITY_MISSING",
                        "Candidate integrity metadata is missing.",
                    )
                self._progress(
                    snapshot_id,
                    started,
                    state=COPYING_IMAGES,
                    current_stage="copying_images",
                    current_split=split,
                    current_candidate_display_name=local_id,
                    completed_files=completed_files,
                    completed_bytes=completed_bytes,
                )

                def on_chunk(amount: int) -> None:
                    nonlocal completed_bytes
                    completed_bytes += amount

                copied = _copy_image_verified(
                    source,
                    contained_path(stage, image_rel),
                    str(expected["image_content_digest"]),
                    cancel_event=cancel_event,
                    chunk_bytes=self.chunk_bytes,
                    on_chunk=on_chunk,
                    chunk_hook=self.chunk_hook,
                )
                completed_files += 1
                emitted.append(
                    {
                        "relative_path": image_rel,
                        "file_type": "image",
                        "byte_size": copied,
                        "sha256": str(expected["image_content_digest"]),
                    }
                )
                self._progress(
                    snapshot_id,
                    started,
                    state=WRITING_ANNOTATIONS,
                    current_stage="writing_annotations",
                    completed_files=completed_files,
                    completed_bytes=completed_bytes,
                )
                annotation, source_format, source_file_digest = _canonical_segmentation_annotation(
                    snapshot_image_id=local_id,
                    stable_id=stable_id,
                    rel_path=item.rel_path,
                    dataset_root=dataset_root,
                    annotation_source=str(spec["annotation_source"]),
                    provenance=str(compatibility.provenance),
                    class_labels=class_labels,
                    class_map=list(spec["class_map"]),
                )
                if compatibility.provenance != CONFIRMED_EMPTY and source_file_digest != expected["annotation_digest"]:
                    raise SnapshotMaterializationError(
                        "SOURCE_ANNOTATION_DIGEST_MISMATCH",
                        "A segmentation source annotation changed during materialization.",
                    )
                annotation_size, annotation_digest = _atomic_write_json(
                    contained_path(stage, annotation_rel), annotation
                )
                completed_files += 1
                emitted.append(
                    {
                        "relative_path": annotation_rel,
                        "file_type": "canonical_segmentation_annotation",
                        "byte_size": annotation_size,
                        "sha256": annotation_digest,
                    }
                )
                approval = (
                    load_approval_manifest(dataset_root, item.rel_path)
                    .get("approvals", {})
                    .get(normalize_rel_path(item.rel_path))
                    if spec["annotation_source"] == APP_OUTPUT
                    else None
                )
                row = {
                    "snapshot_image_id": local_id,
                    "stable_candidate_id": stable_id,
                    "original_normalized_relative_identity": normalize_rel_path(item.rel_path),
                    "split": split,
                    "image_filename": Path(image_rel).name,
                    "annotation_filename": Path(annotation_rel).name,
                    "image_relative_path": image_rel,
                    "annotation_relative_path": annotation_rel,
                    "annotation_source": spec["annotation_source"],
                    "provenance": compatibility.provenance,
                    "image_digest": expected["image_content_digest"],
                    "annotation_digest": annotation_digest,
                    "source_annotation_digest": expected["annotation_digest"],
                    "confirmed_empty": compatibility.provenance == CONFIRMED_EMPTY,
                    "original_recognized_split": detect_original_split(item.rel_path),
                    "membership_source": _membership_source(spec["split_policy"]),
                }
                local_rows.append(row)
                source_rows.append(
                    {
                        "snapshot_image_id": local_id,
                        "stable_candidate_id": stable_id,
                        "source_domain": spec["annotation_source"],
                        "source_format": source_format,
                        "source_annotation_file_digest": source_file_digest,
                        "finalized_annotation_digest": expected["annotation_digest"],
                        "readiness_digest": expected["readiness_digest"],
                        "approval_digest": expected.get("approval_digest"),
                        "approval_state": approval.get("state") if isinstance(approval, Mapping) else None,
                        "object_count": len(annotation["objects"]),
                        "negative_example": annotation["negative_example"],
                        "conversion_provenance": compatibility.provenance,
                    }
                )
            timings["image_copy_and_annotation_ms"] = (time.perf_counter() - copy_started) * 1000

            if cancel_event.is_set():
                raise SnapshotCancelled()
            self._progress(
                snapshot_id,
                started,
                state=WRITING_MANIFESTS,
                current_stage="writing_manifests",
                completed_files=completed_files,
                completed_bytes=completed_bytes,
                current_candidate_display_name=None,
                current_split=None,
            )
            manifests_started = time.perf_counter()
            metadata_payloads = {
                "class_map.json": (
                    "class_map",
                    {
                        "schema_version": 1,
                        "ordering_policy": "application_class_id_ascending_v1",
                        "class_map_digest": spec["integrity"]["class_map_digest"],
                        "items": spec["class_map"],
                    },
                ),
                "split_manifest.json": (
                    "split_manifest",
                    {
                        "schema_version": 1,
                        "split_policy": spec["split_policy"],
                        "split_manifest_digest": spec["integrity"]["split_manifest_digest"],
                        "train_candidate_ids": spec["train_candidate_ids"],
                        "validation_candidate_ids": spec["validation_candidate_ids"],
                        "excluded_candidates": spec["excluded_candidates"],
                        "membership": local_rows,
                    },
                ),
                "conversion_policy.json": (
                    "conversion_policy",
                    {
                        "schema_version": 1,
                        **spec["conversion_policy"],
                        "geometry_canonicalization": "polygon_xy_pixels_winding_start_normalized_v1",
                        "object_ordering": "class_index_polygon_source_identity_v1",
                    },
                ),
                "parameters.json": (
                    "parameters",
                    {
                        "schema_version": 1,
                        "adapter_id": spec["training_adapter_id"],
                        "parameter_digest": spec["integrity"]["parameter_digest"],
                        "parameters": spec["parameters"],
                    },
                ),
                "checkpoint_reference.json": (
                    "checkpoint_reference",
                    {
                        "schema_version": 1,
                        **spec["base_checkpoint_reference"],
                        "checkpoint_bytes_copied": False,
                    },
                ),
                "provenance.json": (
                    "provenance",
                    {
                        "schema_version": 1,
                        "annotation_source": spec["annotation_source"],
                        "conversion_policy_version": spec["conversion_policy"]["version"],
                        "candidates": source_rows,
                    },
                ),
                "source_manifest.json": (
                    "source_manifest",
                    {
                        "schema_version": 1,
                        "dataset_id": spec["dataset_id"],
                        "source_paths_exposed": False,
                        "physical_copy_policy": "byte_for_byte_no_links_v1",
                        "candidates": source_rows,
                    },
                ),
            }
            for relative, (file_type, payload) in metadata_payloads.items():
                size, digest = _atomic_write_json(contained_path(stage, relative), payload)
                emitted.append(
                    {
                        "relative_path": relative,
                        "file_type": file_type,
                        "byte_size": size,
                        "sha256": digest,
                    }
                )

            final_preview = dict(revalidate())
            final_spec = final_preview.get("specification", {})
            stale, reasons = validate_specification_staleness(finalized, final_spec)
            if stale or final_preview.get("specification_state") != "valid":
                raise SnapshotMaterializationError(
                    "SPECIFICATION_CHANGED_DURING_MATERIALIZATION",
                    "Authoritative segmentation inputs changed during snapshot creation: "
                    + ", ".join(reasons or ("SPECIFICATION_INPUTS_CHANGED",)),
                )

            final_content_digest = _content_digest(emitted)
            checkpoint_payload = metadata_payloads["checkpoint_reference.json"][1]
            manifest_payload = {
                "schema_version": 1,
                "snapshot_id": snapshot_id,
                "specification_id": spec["specification_id"],
                "specification_digest": spec["integrity"]["specification_digest"],
                "content_digest": final_content_digest,
                "dataset_id": spec["dataset_id"],
                "model_family_id": spec["model_family_id"],
                "training_adapter_id": spec["training_adapter_id"],
                "task": "instance_segmentation",
                "annotation_source": spec["annotation_source"],
                "candidate_count": len(local_rows),
                "train_count": len(train_ids),
                "validation_count": len(validation_ids),
                "confirmed_empty_count": sum(row["confirmed_empty"] for row in local_rows),
                "canonical_serialization": CANONICAL_SERIALIZATION,
                "canonical_annotation_schema_version": SEGMENTATION_CANONICAL_ANNOTATION_SCHEMA_VERSION,
                "conversion_policy_version": spec["conversion_policy"]["version"],
                "warnings_accepted": spec.get("warnings", []),
                "base_checkpoint_reference": checkpoint_payload,
            }
            manifest_size, manifest_digest = _atomic_write_json(
                contained_path(stage, "manifest.json"), manifest_payload
            )
            emitted.append(
                {
                    "relative_path": "manifest.json",
                    "file_type": "snapshot_manifest",
                    "byte_size": manifest_size,
                    "sha256": manifest_digest,
                }
            )
            integrity_payload = {
                "schema_version": 1,
                "verification_result": "verified",
                "verification_timestamp": utc_now(),
                "files": sorted(emitted, key=lambda item: item["relative_path"]),
                "aggregate_file_count": len(emitted) + 1,
                "aggregate_content_bytes": sum(item["byte_size"] for item in emitted),
                "expected_candidate_count": len(spec["included_candidate_ids"]),
                "actual_candidate_count": len(local_rows),
                "expected_train_count": len(spec["train_candidate_ids"]),
                "actual_train_count": len(train_ids),
                "expected_validation_count": len(spec["validation_candidate_ids"]),
                "actual_validation_count": len(validation_ids),
                "manifest_digest": manifest_digest,
                "specification_digest": spec["integrity"]["specification_digest"],
                "content_digest": final_content_digest,
                "integrity_self_description": "registry_sha256_of_final_integrity_file",
            }
            _integrity_size, integrity_digest = _atomic_write_json(
                contained_path(stage, "integrity.json"), integrity_payload
            )
            timings["manifest_generation_ms"] = (time.perf_counter() - manifests_started) * 1000

            self._progress(snapshot_id, started, state=VERIFYING, current_stage="verifying", cancellable=True)
            verify_started = time.perf_counter()
            (stage / STAGING_STATE_FILENAME).unlink()
            verification = verify_snapshot_directory(stage)
            if not verification["verified"]:
                raise SnapshotMaterializationError(
                    "INTEGRITY_VERIFICATION_FAILED",
                    str(verification.get("error") or "Snapshot integrity verification failed."),
                )
            if cancel_event.is_set():
                raise SnapshotCancelled()
            timings["integrity_verification_ms"] = (time.perf_counter() - verify_started) * 1000

            self._progress(snapshot_id, started, state=PROMOTING, current_stage="promoting", cancellable=False)
            promote_started = time.perf_counter()
            with self._lock:
                if cancel_event.is_set():
                    raise SnapshotCancelled()
                if final.exists():
                    raise SnapshotMaterializationError(
                        "SNAPSHOT_ID_CONFLICT",
                        "The final snapshot destination appeared concurrently.",
                    )
                os.replace(stage, final)
                stage = None
            post = verify_snapshot_directory(final)
            if not post["verified"]:
                raise SnapshotMaterializationError(
                    "PROMOTED_SNAPSHOT_VERIFICATION_FAILED",
                    "The promoted segmentation snapshot could not be verified.",
                )
            _set_read_only(final)
            timings["promotion_ms"] = (time.perf_counter() - promote_started) * 1000
            timings["total_ms"] = (time.monotonic() - started) * 1000
            ready = {
                **record,
                "state": READY,
                "current_stage": "ready",
                "materialized_bytes": int(post["total_bytes"]),
                "completed_bytes": int(record.get("total_bytes", 0)),
                "completed_files": int(record.get("total_files", 0)),
                "completed_at": utc_now(),
                "updated_at": utc_now(),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "estimated_remaining_seconds": 0.0,
                "failure_code": None,
                "failure_message": None,
                "manifest_relative_path": "manifest.json",
                "integrity_status": "verified",
                "content_digest": post["content_digest"],
                "integrity_file_sha256": integrity_digest,
                "cancellable": False,
                "current_split": None,
                "current_candidate_display_name": None,
                "performance_metrics_ms": {key: round(value, 3) for key, value in timings.items()},
            }
            self.registry.put(ready)
        except SnapshotCancelled:
            cleaned = _safe_remove_staging(self.snapshots_root, stage)
            current = self.registry.get_internal(snapshot_id)
            if current and current.get("state") != READY:
                self.registry.update(
                    snapshot_id,
                    state=CANCELLED,
                    current_stage="cancelled",
                    failure_code=None,
                    failure_message=None,
                    cancellable=False,
                    residual_staging=not cleaned,
                )
        except Exception as exc:
            cleaned = _safe_remove_staging(self.snapshots_root, stage)
            code = exc.code if isinstance(exc, SnapshotMaterializationError) else "SEGMENTATION_SNAPSHOT_MATERIALIZATION_FAILED"
            message = exc.safe_message if isinstance(exc, SnapshotMaterializationError) else "Segmentation snapshot materialization failed safely."
            current = self.registry.get_internal(snapshot_id)
            if current and current.get("state") != READY:
                self.registry.update(
                    snapshot_id,
                    state=FAILED,
                    current_stage="failed",
                    failure_code=code,
                    failure_message=message,
                    integrity_status="failed",
                    cancellable=False,
                    residual_staging=not cleaned,
                )
        finally:
            with self._lock:
                self._cancel.pop(snapshot_id, None)
                self._futures.pop(snapshot_id, None)

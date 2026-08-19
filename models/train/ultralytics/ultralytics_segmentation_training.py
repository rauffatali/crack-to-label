"""Framework-inert execution primitives for YOLO11 segmentation training."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Mapping

from core.trainer.local_execution import (
    LocalExecutionError,
    canonical_json_bytes,
    local_environment_preflight,
    sha256_bytes,
    sha256_file,
)
from core.trainer.segmentation_checkpoints import (
    SEGMENTATION_FAMILY_ID,
    validate_segmentation_checkpoint_reference,
)
from core.trainer.snapshot_materialization import contained_path, verify_snapshot_directory
from .ultralytics_common import ParameterValidationError
from .ultralytics_segmentation import UltralyticsYoloSegmentationAdapter
from .ultralytics_training import (
    MAX_ULTRALYTICS_VERSION,
    MIN_ULTRALYTICS_VERSION,
    OPTIONAL_TRAINING_ARTIFACTS,
    REQUIRED_TRAINING_ARTIFACTS,
    REAL_EXECUTION_MODE,
    _safe_mps_probe,
    _safe_nvidia_smi,
    package_version,
    ultralytics_version_supported,
)

SEGMENTATION_REAL_WORKER_ENTRYPOINT_ID = "trainer-ultralytics-segmentation-training-v1"
SEGMENTATION_EXECUTION_BUNDLE_SCHEMA_VERSION = 1
SEGMENTATION_DERIVED_DATASET_SCHEMA_VERSION = 1
SEGMENTATION_TRAINING_REPORT_SCHEMA_VERSION = 1
SEGMENTATION_TRAINING_ARTIFACT_MANIFEST_SCHEMA_VERSION = 1
SUPPORTED_MODEL_SIZES = frozenset({"nano", "small"})
SUPPORTED_DEVICES = frozenset({"cpu", "cuda:0", "mps"})


def validate_segmentation_training_parameters(values: Mapping[str, Any]) -> dict[str, Any]:
    try:
        result = UltralyticsYoloSegmentationAdapter().validate_parameters(values)
    except ParameterValidationError as exc:
        raise LocalExecutionError("TRAINING_PARAMETERS_INVALID", str(exc)) from exc
    if result["base_model_family"] != "YOLO11":
        raise LocalExecutionError(
            "MODEL_FAMILY_UNSUPPORTED", "Only YOLO11 Segmentation is supported."
        )
    if result["model_size"] not in SUPPORTED_MODEL_SIZES:
        raise LocalExecutionError(
            "MODEL_SIZE_PLANNING_ONLY",
            "YOLO11 Segmentation Medium is planning-only; local training supports Nano and Small.",
        )
    if result["device"] not in SUPPORTED_DEVICES:
        raise LocalExecutionError(
            "DEVICE_UNSUPPORTED",
            "Select CPU, the validated CUDA device, or Apple MPS.",
        )
    if result["pretrained"] is not True:
        raise LocalExecutionError(
            "BASE_CHECKPOINT_REQUIRED",
            "Real local segmentation training requires a policy-approved local base checkpoint.",
        )
    return result


def _format_number(value: float) -> str:
    if not math.isfinite(value):
        raise LocalExecutionError(
            "YOLO_COORDINATE_INVALID", "A normalized polygon coordinate is not finite."
        )
    return f"{value:.8f}".rstrip("0").rstrip(".")


def _polygon_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    total = 0.0
    for index, point in enumerate(points):
        nxt = points[(index + 1) % len(points)]
        total += point[0] * nxt[1] - nxt[0] * point[1]
    return abs(total) / 2.0


def _copy_physical(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_file():
        raise LocalExecutionError(
            "SNAPSHOT_IMAGE_INVALID", "A snapshot image is not a regular file."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    shutil.copystat(source, destination, follow_symlinks=False)
    if (
        source.stat().st_size != destination.stat().st_size
        or sha256_file(source) != sha256_file(destination)
    ):
        raise LocalExecutionError(
            "EXECUTION_IMAGE_COPY_FAILED",
            "A derived segmentation dataset image copy failed verification.",
        )
    source_stat, copied_stat = source.stat(), destination.stat()
    if source_stat.st_ino and copied_stat.st_ino and (
        source_stat.st_dev,
        source_stat.st_ino,
    ) == (copied_stat.st_dev, copied_stat.st_ino):
        raise LocalExecutionError(
            "LINKED_EXECUTION_IMAGE_REJECTED",
            "Derived segmentation images must be physical copies.",
        )


def verify_segmentation_ultralytics_dataset(
    root: Path,
    expected: Mapping[str, Mapping[str, Any]],
    class_count: int,
) -> dict[str, Any]:
    actual_images = {
        path.relative_to(root).as_posix()
        for path in (root / "images").glob("*/*")
        if path.is_file()
    }
    actual_labels = {
        path.relative_to(root).as_posix()
        for path in (root / "labels").glob("*/*.txt")
        if path.is_file()
    }
    if actual_images != {str(item["image"]) for item in expected.values()}:
        raise LocalExecutionError(
            "EXECUTION_IMAGE_SET_INVALID", "Derived segmentation image membership is invalid."
        )
    if actual_labels != {str(item["label"]) for item in expected.values()}:
        raise LocalExecutionError(
            "EXECUTION_LABEL_SET_INVALID", "Derived segmentation label membership is invalid."
        )
    object_count = 0
    for item in expected.values():
        label = contained_path(root, item["label"], must_exist=True)
        lines = [line.strip() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(lines) != int(item["objects"]):
            raise LocalExecutionError(
                "EXECUTION_LABEL_COUNT_INVALID", "Derived segmentation object count is invalid."
            )
        if bool(item["empty"]) != (len(lines) == 0):
            raise LocalExecutionError(
                "EXECUTION_EMPTY_LABEL_INVALID", "Derived segmentation negative-label state is invalid."
            )
        for line in lines:
            parts = line.split()
            if len(parts) < 7 or (len(parts) - 1) % 2:
                raise LocalExecutionError(
                    "EXECUTION_LABEL_FORMAT_INVALID", "A YOLO segmentation row is malformed."
                )
            try:
                class_index = int(parts[0])
                values = [float(value) for value in parts[1:]]
            except ValueError as exc:
                raise LocalExecutionError(
                    "EXECUTION_LABEL_FORMAT_INVALID", "A YOLO segmentation row is malformed."
                ) from exc
            if class_index < 0 or class_index >= class_count:
                raise LocalExecutionError(
                    "CLASS_INDEX_INVALID", "A YOLO segmentation class index is invalid."
                )
            if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
                raise LocalExecutionError(
                    "YOLO_COORDINATE_INVALID", "A normalized polygon coordinate is invalid."
                )
            points = list(zip(values[0::2], values[1::2]))
            if len(set(points)) < 3 or _polygon_area(points) <= 0:
                raise LocalExecutionError(
                    "YOLO_COORDINATE_INVALID", "A normalized segmentation polygon has zero area."
                )
        object_count += len(lines)
    return {
        "verified": True,
        "image_count": len(actual_images),
        "label_count": len(actual_labels),
        "object_count": object_count,
    }


def prepare_ultralytics_segmentation_dataset(
    *, snapshot_dir: Path, workspace_dir: Path, expected_snapshot_digest: str
) -> dict[str, Any]:
    """Physically derive a YOLO segmentation dataset from polygon snapshots."""
    snapshot_dir = Path(snapshot_dir).absolute()
    workspace_dir = Path(workspace_dir).absolute()
    before = verify_snapshot_directory(snapshot_dir)
    if not before["verified"] or before["content_digest"] != expected_snapshot_digest:
        raise LocalExecutionError(
            "SNAPSHOT_INTEGRITY_FAILED", "Segmentation snapshot integrity verification failed."
        )
    manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("task") != "instance_segmentation":
        raise LocalExecutionError(
            "SNAPSHOT_TASK_MISMATCH", "The snapshot is not an instance-segmentation snapshot."
        )
    root = contained_path(workspace_dir, "ultralytics_dataset")
    if root.exists():
        raise LocalExecutionError(
            "EXECUTION_DATASET_EXISTS", "The attempt segmentation dataset already exists."
        )
    root.mkdir(parents=True)
    split_doc = json.loads((snapshot_dir / "split_manifest.json").read_text(encoding="utf-8"))
    class_doc = json.loads((snapshot_dir / "class_map.json").read_text(encoding="utf-8"))
    class_items = sorted(
        class_doc.get("items") or [], key=lambda item: int(item["training_index"])
    )
    if [int(item["training_index"]) for item in class_items] != list(range(len(class_items))):
        raise LocalExecutionError(
            "CLASS_MAP_INVALID", "The frozen segmentation class map is not contiguous."
        )
    expected: dict[str, dict[str, Any]] = {}
    total_objects = 0
    empty_count = 0
    for row in sorted(
        split_doc.get("membership") or [],
        key=lambda item: (str(item["split"]), str(item["snapshot_image_id"])),
    ):
        split = "val" if row["split"] in {"validation", "val"} else "train"
        if split not in {"train", "val"}:
            raise LocalExecutionError("SPLIT_INVALID", "Snapshot split membership is invalid.")
        source_image = contained_path(snapshot_dir, row["image_relative_path"], must_exist=True)
        suffix = source_image.suffix.lower()
        image_rel = Path("images") / split / f"{row['snapshot_image_id']}{suffix}"
        label_rel = Path("labels") / split / f"{row['snapshot_image_id']}.txt"
        _copy_physical(source_image, contained_path(root, image_rel))
        annotation_path = contained_path(
            snapshot_dir, row["annotation_relative_path"], must_exist=True
        )
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        if annotation.get("task") != "instance_segmentation":
            raise LocalExecutionError(
                "CANONICAL_ANNOTATION_TASK_INVALID",
                "A canonical annotation is not segmentation geometry.",
            )
        width, height = int(annotation["width"]), int(annotation["height"])
        if width <= 0 or height <= 0:
            raise LocalExecutionError(
                "IMAGE_DIMENSIONS_INVALID", "Canonical segmentation image dimensions are invalid."
            )
        objects = sorted(
            annotation.get("objects") or [],
            key=lambda item: (
                int(item["class_index"]),
                list(item["polygon_xy_pixels"]),
                str(item.get("source_annotation_id") or ""),
            ),
        )
        lines: list[str] = []
        seen: set[str] = set()
        for item in objects:
            class_index = int(item["class_index"])
            if class_index < 0 or class_index >= len(class_items):
                raise LocalExecutionError(
                    "CLASS_INDEX_INVALID", "A canonical segmentation class index is invalid."
                )
            polygon = item.get("polygon_xy_pixels")
            if not isinstance(polygon, list) or len(polygon) < 3:
                raise LocalExecutionError(
                    "YOLO_COORDINATE_INVALID", "A canonical segmentation polygon is invalid."
                )
            normalized: list[float] = []
            pixel_points: list[tuple[float, float]] = []
            for point in polygon:
                if not isinstance(point, list) or len(point) != 2:
                    raise LocalExecutionError(
                        "YOLO_COORDINATE_INVALID", "A canonical segmentation point is invalid."
                    )
                x, y = float(point[0]), float(point[1])
                if (
                    not math.isfinite(x)
                    or not math.isfinite(y)
                    or x < 0
                    or y < 0
                    or x > width
                    or y > height
                ):
                    raise LocalExecutionError(
                        "YOLO_COORDINATE_INVALID", "A canonical segmentation point is outside the image."
                    )
                pixel_points.append((x, y))
                normalized.extend((x / width, y / height))
            if len(set(pixel_points)) < 3 or _polygon_area(pixel_points) <= 0:
                raise LocalExecutionError(
                    "YOLO_COORDINATE_INVALID", "A canonical segmentation polygon has zero area."
                )
            line = " ".join(
                [str(class_index), *(_format_number(value) for value in normalized)]
            )
            identity = str(item.get("source_annotation_id") or line)
            if identity in seen:
                raise LocalExecutionError(
                    "DUPLICATE_INSTANCE", "Duplicate canonical segmentation instances are rejected."
                )
            seen.add(identity)
            lines.append(line)
        if bool(annotation.get("negative_example")):
            if lines:
                raise LocalExecutionError(
                    "NEGATIVE_ANNOTATION_INVALID", "A confirmed-empty segmentation label is not empty."
                )
            empty_count += 1
        label_path = contained_path(root, label_rel)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_bytes(("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"))
        expected[row["snapshot_image_id"]] = {
            "split": split,
            "image": image_rel.as_posix(),
            "label": label_rel.as_posix(),
            "objects": len(lines),
            "empty": not lines,
        }
        total_objects += len(lines)

    data_payload = {
        "path": root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_items),
        "names": {
            str(item["training_index"]): str(item["name"]) for item in class_items
        },
    }
    data_path = contained_path(root, "data.yaml")
    data_path.write_bytes(canonical_json_bytes(data_payload))
    inventory = verify_segmentation_ultralytics_dataset(root, expected, len(class_items))
    after = verify_snapshot_directory(snapshot_dir)
    if not after["verified"] or after["content_digest"] != before["content_digest"]:
        raise LocalExecutionError(
            "SNAPSHOT_MUTATED", "Segmentation snapshot integrity changed during dataset preparation."
        )
    report = {
        "schema_version": SEGMENTATION_DERIVED_DATASET_SCHEMA_VERSION,
        "task": "instance_segmentation",
        "snapshot_content_digest_before": before["content_digest"],
        "snapshot_content_digest_after": after["content_digest"],
        "dataset_root_relative": "workspace/ultralytics_dataset",
        "physical_copy_policy": "byte_for_byte_no_links_v1",
        "image_count": len(expected),
        "train_count": sum(item["split"] == "train" for item in expected.values()),
        "validation_count": sum(item["split"] == "val" for item in expected.values()),
        "object_count": total_objects,
        "confirmed_empty_count": empty_count,
        "class_count": len(class_items),
        "class_map_digest": class_doc.get("class_map_digest"),
        "data_yaml_sha256": sha256_file(data_path),
        "inventory": inventory,
    }
    report["dataset_digest"] = sha256_bytes(
        canonical_json_bytes(report, pretty=False)
    )
    return report


def segmentation_training_preflight(
    *,
    run_root: Path,
    snapshot_root: Path,
    weights_root: Path,
    parameters: Mapping[str, Any],
    checkpoint_registry_id: str | None,
    active_inference: Mapping[str, Any] | None = None,
    snapshot_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    reasons: list[str] = []
    warnings: list[dict[str, str]] = []
    try:
        validated = validate_segmentation_training_parameters(parameters)
    except LocalExecutionError as exc:
        validated = dict(parameters)
        reasons.append(exc.code)
    ultralytics_version = package_version("ultralytics")
    torch_version = package_version("torch")
    if ultralytics_version is None:
        reasons.append("ULTRALYTICS_MISSING")
    elif not ultralytics_version_supported(ultralytics_version):
        reasons.append("ULTRALYTICS_VERSION_INCOMPATIBLE")
    if torch_version is None:
        reasons.append("PYTORCH_MISSING")
    if importlib.util.find_spec(
        "models.train.ultralytics.ultralytics_segmentation_training_worker"
    ) is None:
        reasons.append("TRAINING_WORKER_UNAVAILABLE")
    run_root = Path(run_root).absolute()
    run_root.mkdir(parents=True, exist_ok=True)
    if not os.access(run_root, os.W_OK):
        reasons.append("RUN_ROOT_NOT_WRITABLE")
    if not os.access(snapshot_root, os.R_OK):
        reasons.append("SNAPSHOT_ROOT_NOT_READABLE")
    disk = shutil.disk_usage(run_root)
    host = local_environment_preflight(
        run_root=run_root,
        snapshot_root=snapshot_root,
        active_inference=active_inference,
    )
    estimated = int((snapshot_record or {}).get("materialized_bytes") or 0) * 2 + 256 * 1024 * 1024
    if disk.free < max(estimated, 256 * 1024 * 1024):
        reasons.append("INSUFFICIENT_DISK")
    checkpoint = None
    try:
        checkpoint = validate_segmentation_checkpoint_reference(
            weights_root=weights_root,
            registry_id=checkpoint_registry_id,
            family_id=SEGMENTATION_FAMILY_ID,
            model_size=str(validated.get("model_size") or ""),
            pretrained=True,
        ).to_dict()
        if checkpoint["availability_status"] != "available" or checkpoint["checksum_status"] not in {
            "local_hash_calculated", "local_hash_cached"
        }:
            reasons.extend(checkpoint["blocking_reasons"] or ["BASE_CHECKPOINT_UNAVAILABLE"])
    except Exception:
        reasons.append("BASE_CHECKPOINT_INVALID")
    cuda = _safe_nvidia_smi()
    mps = _safe_mps_probe()
    device = validated.get("device")
    if device == "cuda:0" and cuda["availability"] != "AVAILABLE":
        reasons.append("CUDA_DEVICE_UNAVAILABLE")
    if device == "mps" and mps["availability"] != "AVAILABLE":
        reasons.append("MPS_DEVICE_UNAVAILABLE")
    inference = dict(active_inference or {})
    if any(bool(inference.get(key)) for key in ("unsaved_annotation_work", "annotation_save_in_progress", "unresolved_preview")):
        reasons.append("UNSAVED_ANNOTATION_WORK")
    if int(inference.get("active_requests") or 0) > 0:
        reasons.append("ACTIVE_INFERENCE_REQUESTS")
    accelerator = device in {"cuda:0", "mps"}
    needs_unload = bool(accelerator and inference.get("active_model"))
    if needs_unload:
        warnings.append(
            {
                "code": "INFERENCE_UNLOAD_CONFIRMATION_REQUIRED",
                "message": "The active inference model must be explicitly unloaded before accelerated segmentation training.",
            }
        )
    state = "UNSUPPORTED" if reasons else (
        "REQUIRES_INFERENCE_UNLOAD" if needs_unload else (
            "SUPPORTED_WITH_WARNINGS" if warnings else "SUPPORTED"
        )
    )
    return {
        "schema_version": 1,
        "state": state,
        "reason_codes": sorted(set(reasons)),
        "warnings": warnings,
        "python": host.get("python"),
        "platform": host.get("platform"),
        "application_worker_module_available": "TRAINING_WORKER_UNAVAILABLE" not in reasons,
        "process_launch_supported": True,
        "run_root_writable": "RUN_ROOT_NOT_WRITABLE" not in reasons,
        "snapshot_root_readable": "SNAPSHOT_ROOT_NOT_READABLE" not in reasons,
        "free_disk_bytes": disk.free,
        "estimated_required_disk_bytes": estimated,
        "total_memory_bytes": host.get("total_memory_bytes"),
        "available_memory_bytes": host.get("available_memory_bytes"),
        "cpu_count": host.get("cpu_count"),
        "cuda": cuda,
        "mps": mps,
        "gpu": (
            (cuda.get("devices") or [{}])[0]
            if device == "cuda:0"
            else {"identity": "Apple Metal Performance Shaders", "availability": mps.get("availability"), "unified_memory": True}
            if device == "mps"
            else {}
        ),
        "active_inference": inference,
        "framework_metadata": {
            "ultralytics_version": ultralytics_version,
            "torch_version": torch_version,
            "metadata_only": True,
            "task": "instance_segmentation",
        },
        "checkpoint": checkpoint,
        "offline_required": True,
        "network_required": False,
        "training_supported": not reasons,
        "can_start_training": not reasons,
        "inference_unload_required": needs_unload,
    }


def build_segmentation_execution_bundle(
    *,
    run: Mapping[str, Any],
    attempt_id: str,
    parameters: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    environment: Mapping[str, Any],
    resources: Mapping[str, Any],
    dataset_report: Mapping[str, Any],
) -> dict[str, Any]:
    validated = validate_segmentation_training_parameters(parameters)
    checkpoint_payload = {
        key: checkpoint.get(key)
        for key in (
            "registry_id", "display_name", "framework", "task", "family_id",
            "model_size", "file_size_bytes", "sha256", "trust_category",
            "availability_status", "compatibility_status", "checksum_status",
        )
    }
    if (
        not checkpoint_payload["registry_id"]
        or not checkpoint_payload["sha256"]
        or checkpoint_payload["availability_status"] != "available"
        or checkpoint_payload["compatibility_status"] != "compatible"
        or checkpoint_payload["task"] != "instance_segmentation"
    ):
        raise LocalExecutionError(
            "BASE_CHECKPOINT_INVALID", "The policy-approved segmentation base checkpoint is invalid."
        )
    semantic = {
        "schema_version": SEGMENTATION_EXECUTION_BUNDLE_SCHEMA_VERSION,
        "run_id": run["run_id"],
        "attempt_id": attempt_id,
        "snapshot_id": run["snapshot_id"],
        "snapshot_content_digest": run["snapshot_content_digest"],
        "snapshot_specification_digest": run["snapshot_specification_digest"],
        "model_family_id": run["model_family_id"],
        "training_adapter_id": run["training_adapter_id"],
        "executor_id": "local",
        # The durable supervisor's existing real-local execution identity is
        # intentionally retained for backward compatibility; task identity is
        # separately sealed below and in the worker entrypoint.
        "execution_mode": REAL_EXECUTION_MODE,
        "training_task": "instance_segmentation",
        "diagnostic_only": False,
        "validated_parameters": dict(sorted(validated.items())),
        "parameter_digest": sha256_bytes(canonical_json_bytes(validated, pretty=False)),
        "class_map_digest": dataset_report.get("class_map_digest"),
        "derived_dataset_digest": dataset_report.get("dataset_digest"),
        "base_checkpoint": checkpoint_payload,
        "environment_identity": {
            "python": environment.get("python"),
            "platform": environment.get("platform"),
            "framework_metadata": environment.get("framework_metadata"),
        },
        "resource_contract": {
            "device": validated["device"],
            "exclusive_lease_acquired": bool(resources.get("exclusive_lease_acquired")),
            "inference_unloaded": bool(resources.get("inference_unloaded")),
        },
        "worker_entrypoint_id": SEGMENTATION_REAL_WORKER_ENTRYPOINT_ID,
        "artifact_contract": {
            "required": sorted(REQUIRED_TRAINING_ARTIFACTS),
            "optional": sorted(OPTIONAL_TRAINING_ARTIFACTS),
            "model_registration_allowed": False,
            "model_activation_allowed": False,
        },
        "event_protocol_version": 1,
        "network_required": False,
    }
    digest = sha256_bytes(canonical_json_bytes(semantic, pretty=False))
    return {
        **semantic,
        "bundle_id": f"execution-bundle-{digest[7:31]}",
        "bundle_digest": digest,
    }


def validate_segmentation_execution_bundle(bundle: Mapping[str, Any]) -> None:
    if bundle.get("schema_version") != SEGMENTATION_EXECUTION_BUNDLE_SCHEMA_VERSION:
        raise LocalExecutionError("BUNDLE_SCHEMA_UNSUPPORTED", "Segmentation training bundle schema is invalid.")
    if bundle.get("worker_entrypoint_id") != SEGMENTATION_REAL_WORKER_ENTRYPOINT_ID:
        raise LocalExecutionError("ENTRYPOINT_REJECTED", "The segmentation training worker is not allowlisted.")
    if bundle.get("execution_mode") != REAL_EXECUTION_MODE or bundle.get("training_task") != "instance_segmentation":
        raise LocalExecutionError("EXECUTION_MODE_REJECTED", "The segmentation execution contract is invalid.")
    semantic = {
        key: value for key, value in bundle.items() if key not in {"bundle_id", "bundle_digest"}
    }
    if bundle.get("bundle_digest") != sha256_bytes(canonical_json_bytes(semantic, pretty=False)):
        raise LocalExecutionError("BUNDLE_DIGEST_MISMATCH", "The segmentation bundle digest is invalid.")
    validate_segmentation_training_parameters(bundle.get("validated_parameters") or {})
    serialized = json.dumps(bundle, sort_keys=True)
    if any(marker in serialized for marker in ('"command"', '"shell"', '"environment_variables"', '"output_directory"', '"callback"')):
        raise LocalExecutionError("UNSAFE_EXECUTION_INPUT", "The segmentation execution bundle contains unsafe input.")

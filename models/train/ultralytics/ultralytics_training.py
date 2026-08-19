"""Phase 1F local Ultralytics detection execution primitives.

Everything in this module is framework-independent.  In particular it must
remain safe to import in FastAPI: Ultralytics and torch are imported only by
``models.train.ultralytics.ultralytics_training_worker``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Mapping

from core.trainer.checkpoints import (
    CheckpointReferenceError,
    validate_base_checkpoint_reference,
)
from core.trainer.local_execution import (
    LocalExecutionError,
    canonical_json_bytes,
    local_environment_preflight,
    sha256_bytes,
    sha256_file,
)
from core.trainer.snapshot_materialization import contained_path, verify_snapshot_directory
from .ultralytics_detection import (
    FAMILY_ID,
    UltralyticsYoloDetectionAdapter,
    ParameterValidationError,
)


REAL_EXECUTION_MODE = "ultralytics-detection-training-v1"
REAL_WORKER_ENTRYPOINT_ID = "trainer-ultralytics-detection-training-v1"
DIAGNOSTIC_FAULTS = frozenset({"ultralytics_import_oserror"})
TRAINING_REPORT_SCHEMA_VERSION = 1
DERIVED_DATASET_SCHEMA_VERSION = 1
TRAINING_ARTIFACT_MANIFEST_SCHEMA_VERSION = 1
REQUIRED_TRAINING_ARTIFACTS = frozenset(
    {
        "training_report.json",
        "final_metrics.json",
        "checkpoints/last.pt",
        "artifact_manifest.json",
    }
)
OPTIONAL_TRAINING_ARTIFACTS = frozenset(
    {
        "checkpoints/best.pt",
        "results.csv",
        "args.yaml",
        "results.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
    }
)
SUPPORTED_MODEL_SIZES = frozenset({"nano", "small"})
SUPPORTED_DEVICES = frozenset({"cpu", "cuda:0", "mps"})
MIN_ULTRALYTICS_VERSION = (8, 3, 0)
MAX_ULTRALYTICS_VERSION = (9, 0, 0)
REAL_EXECUTION_BUNDLE_SCHEMA_VERSION = 1


def _version_tuple(value: str | None) -> tuple[int, int, int] | None:
    if not value:
        return None
    pieces: list[int] = []
    for part in value.split("+", 1)[0].split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            return None
        pieces.append(int(digits))
    return tuple((pieces + [0, 0, 0])[:3])  # type: ignore[return-value]


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def ultralytics_version_supported(version: str | None) -> bool:
    parsed = _version_tuple(version)
    return bool(
        parsed
        and MIN_ULTRALYTICS_VERSION <= parsed < MAX_ULTRALYTICS_VERSION
    )


def validate_real_training_parameters(values: Mapping[str, Any]) -> dict[str, Any]:
    try:
        result = UltralyticsYoloDetectionAdapter().validate_parameters(values)
    except ParameterValidationError as exc:
        raise LocalExecutionError("TRAINING_PARAMETERS_INVALID", str(exc)) from exc
    if result["base_model_family"] != "YOLO11":
        raise LocalExecutionError("MODEL_FAMILY_UNSUPPORTED", "Only YOLO11 Detection is supported.")
    if result["model_size"] not in SUPPORTED_MODEL_SIZES:
        raise LocalExecutionError(
            "MODEL_SIZE_PLANNING_ONLY",
            "YOLO11 Medium is planning-only; local training supports Nano and Small.",
        )
    if result["device"] not in SUPPORTED_DEVICES:
        raise LocalExecutionError(
            "DEVICE_UNSUPPORTED",
            "Select CPU, the validated CUDA device, or Apple MPS.",
        )
    if result["pretrained"] is not True:
        raise LocalExecutionError(
            "BASE_CHECKPOINT_REQUIRED",
            "Real local training requires a policy-approved local base checkpoint.",
        )
    return result


def build_real_execution_bundle(
    *,
    run: Mapping[str, Any],
    attempt_id: str,
    parameters: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    environment: Mapping[str, Any],
    resources: Mapping[str, Any],
    dataset_report: Mapping[str, Any],
    diagnostic_only: bool = False,
) -> dict[str, Any]:
    validated = validate_real_training_parameters(parameters)
    checkpoint_payload = {
        key: checkpoint.get(key)
        for key in (
            "registry_id",
            "display_name",
            "framework",
            "task",
            "family_id",
            "model_size",
            "file_size_bytes",
            "sha256",
            "trust_category",
            "availability_status",
            "compatibility_status",
            "checksum_status",
        )
    }
    if (
        not checkpoint_payload["registry_id"]
        or not checkpoint_payload["sha256"]
        or checkpoint_payload["availability_status"] != "available"
        or checkpoint_payload["compatibility_status"] != "compatible"
    ):
        raise LocalExecutionError("BASE_CHECKPOINT_INVALID", "The policy-approved base checkpoint is invalid.")
    semantic = {
        "schema_version": REAL_EXECUTION_BUNDLE_SCHEMA_VERSION,
        "run_id": run["run_id"],
        "attempt_id": attempt_id,
        "snapshot_id": run["snapshot_id"],
        "snapshot_content_digest": run["snapshot_content_digest"],
        "snapshot_specification_digest": run["snapshot_specification_digest"],
        "model_family_id": run["model_family_id"],
        "training_adapter_id": run["training_adapter_id"],
        "executor_id": "local",
        "execution_mode": REAL_EXECUTION_MODE,
        "diagnostic_only": bool(diagnostic_only),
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
        "worker_entrypoint_id": REAL_WORKER_ENTRYPOINT_ID,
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


def validate_real_execution_bundle(bundle: Mapping[str, Any]) -> None:
    if bundle.get("schema_version") != REAL_EXECUTION_BUNDLE_SCHEMA_VERSION:
        raise LocalExecutionError("BUNDLE_SCHEMA_UNSUPPORTED", "Real-training bundle schema is invalid.")
    if bundle.get("worker_entrypoint_id") != REAL_WORKER_ENTRYPOINT_ID:
        raise LocalExecutionError("ENTRYPOINT_REJECTED", "The real-training worker is not allowlisted.")
    if bundle.get("execution_mode") != REAL_EXECUTION_MODE:
        raise LocalExecutionError("EXECUTION_MODE_REJECTED", "The real-training mode is invalid.")
    if not isinstance(bundle.get("diagnostic_only", False), bool):
        raise LocalExecutionError("BUNDLE_SCHEMA_UNSUPPORTED", "The diagnostic mode marker is invalid.")
    semantic = {
        key: value
        for key, value in bundle.items()
        if key not in {"bundle_id", "bundle_digest"}
    }
    if bundle.get("bundle_digest") != sha256_bytes(canonical_json_bytes(semantic, pretty=False)):
        raise LocalExecutionError("BUNDLE_DIGEST_MISMATCH", "The real-training bundle digest is invalid.")
    validate_real_training_parameters(bundle.get("validated_parameters") or {})
    serialized = json.dumps(bundle, sort_keys=True)
    if any(
        marker in serialized
        for marker in (
            '"command"',
            '"shell"',
            '"environment_variables"',
            '"output_directory"',
            '"callback"',
        )
    ):
        raise LocalExecutionError("UNSAFE_EXECUTION_INPUT", "The execution bundle contains unsafe input.")


def _safe_nvidia_smi() -> dict[str, Any]:
    """Metadata-only CUDA query; never imports or initializes torch."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {
            "availability": "UNAVAILABLE",
            "initialized": False,
            "device_count": 0,
            "devices": [],
        }
    try:
        completed = subprocess.run(
            [
                executable,
                "--query-gpu=index,name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            shell=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {
            "availability": "UNKNOWN",
            "initialized": False,
            "device_count": 0,
            "devices": [],
        }
    devices: list[dict[str, Any]] = []
    if completed.returncode == 0:
        for line in completed.stdout.splitlines():
            fields = [item.strip() for item in line.split(",")]
            if len(fields) != 5:
                continue
            try:
                devices.append(
                    {
                        "index": int(fields[0]),
                        "name": fields[1],
                        "total_vram_bytes": int(fields[2]) * 1024 * 1024,
                        "free_vram_bytes": int(fields[3]) * 1024 * 1024,
                        "driver_version": fields[4],
                    }
                )
            except ValueError:
                continue
    return {
        "availability": "AVAILABLE" if devices else "UNAVAILABLE",
        "initialized": False,
        "device_count": len(devices),
        "devices": devices,
    }


@lru_cache(maxsize=1)
def _safe_mps_probe() -> dict[str, Any]:
    """Probe PyTorch MPS support in an isolated child process.

    The Trainer backend intentionally does not import torch in-process during
    preflight.  The short-lived child can safely answer whether this exact
    Python/PyTorch environment was built with MPS and can use it.
    """
    if os.sys.platform != "darwin":
        return {
            "availability": "UNAVAILABLE",
            "built": False,
            "available": False,
            "initialized": False,
            "platform_supported": False,
        }
    probe = (
        "import json, torch; "
        "backend=getattr(torch.backends, 'mps', None); "
        "built=bool(backend and backend.is_built()); "
        "available=bool(backend and backend.is_available()); "
        "print(json.dumps({'built': built, 'available': available}))"
    )
    try:
        completed = subprocess.run(
            [os.sys.executable, "-c", probe],
            check=False,
            capture_output=True,
            text=True,
            shell=False,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return {
            "availability": "UNKNOWN",
            "built": None,
            "available": None,
            "initialized": False,
            "platform_supported": True,
        }
    if completed.returncode != 0:
        return {
            "availability": "UNKNOWN",
            "built": None,
            "available": None,
            "initialized": False,
            "platform_supported": True,
        }
    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        built = bool(payload.get("built"))
        available = bool(payload.get("available"))
    except (IndexError, TypeError, ValueError, json.JSONDecodeError):
        return {
            "availability": "UNKNOWN",
            "built": None,
            "available": None,
            "initialized": False,
            "platform_supported": True,
        }
    return {
        "availability": "AVAILABLE" if built and available else "UNAVAILABLE",
        "built": built,
        "available": available,
        "initialized": False,
        "platform_supported": True,
    }


def real_training_preflight(
    *,
    run_root: Path,
    snapshot_root: Path,
    weights_root: Path,
    parameters: Mapping[str, Any],
    checkpoint_registry_id: str | None,
    active_inference: Mapping[str, Any] | None = None,
    snapshot_record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Conservative metadata-only operational preflight."""
    reasons: list[str] = []
    warnings: list[dict[str, str]] = []
    try:
        validated = validate_real_training_parameters(parameters)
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
        "models.train.ultralytics.ultralytics_training_worker"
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
        checkpoint = validate_base_checkpoint_reference(
            weights_root=weights_root,
            registry_id=checkpoint_registry_id,
            family_id=FAMILY_ID,
            model_size=str(validated.get("model_size") or ""),
            pretrained=True,
        ).to_dict()
        if checkpoint["availability_status"] != "available" or checkpoint["checksum_status"] not in {
            "authority_checksum_verified",
            "authority_checksum_verified_cached",
            "local_hash_calculated",
            "local_hash_cached",
        }:
            reasons.extend(checkpoint["blocking_reasons"] or ["BASE_CHECKPOINT_UNAVAILABLE"])
    except CheckpointReferenceError:
        reasons.append("BASE_CHECKPOINT_INVALID")
    cuda = _safe_nvidia_smi()
    mps = _safe_mps_probe()
    device = validated.get("device")
    if device == "cuda:0" and cuda["availability"] != "AVAILABLE":
        reasons.append("CUDA_DEVICE_UNAVAILABLE")
    if device == "mps" and mps["availability"] != "AVAILABLE":
        reasons.append("MPS_DEVICE_UNAVAILABLE")
    inference = dict(active_inference or {})
    unsaved = any(
        bool(inference.get(key))
        for key in (
            "unsaved_annotation_work",
            "annotation_save_in_progress",
            "unresolved_preview",
        )
    )
    if unsaved:
        reasons.append("UNSAVED_ANNOTATION_WORK")
    if int(inference.get("active_requests") or 0) > 0:
        reasons.append("ACTIVE_INFERENCE_REQUESTS")
    accelerator_training = device in {"cuda:0", "mps"}
    needs_unload = bool(accelerator_training and inference.get("active_model"))
    if needs_unload:
        warnings.append(
            {
                "code": "INFERENCE_UNLOAD_CONFIRMATION_REQUIRED",
                "message": "The active inference model must be explicitly unloaded before accelerated training.",
            }
        )
    state = "UNSUPPORTED" if reasons else (
        "REQUIRES_INFERENCE_UNLOAD" if needs_unload else (
            "SUPPORTED_WITH_WARNINGS" if warnings else "SUPPORTED"
        )
    )
    if device == "cuda:0":
        gpu = (cuda.get("devices") or [{}])[0] if cuda.get("devices") else {}
    elif device == "mps":
        gpu = {
            "identity": "Apple Metal Performance Shaders",
            "availability": mps.get("availability"),
            "unified_memory": True,
            "queried_in_isolated_subprocess": True,
        }
    else:
        gpu = {}
    return {
        "schema_version": 1,
        "state": state,
        "reason_codes": sorted(set(reasons)),
        "warnings": warnings,
        "python": {
            "executable_identity": Path(os.sys.executable).name,
            "version": ".".join(map(str, os.sys.version_info[:3])),
        },
        "platform": os.sys.platform,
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
        "gpu": gpu,
        "active_inference": inference,
        "framework_metadata": {
            "ultralytics_version": ultralytics_version,
            "torch_version": torch_version,
            "metadata_only": True,
            "mps_probe_isolated": True,
        },
        "checkpoint": checkpoint,
        "offline_required": True,
        "network_required": False,
        "training_supported": not reasons,
        "can_start_training": not reasons,
        "inference_unload_required": needs_unload,
    }


def _copy_physical(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_file():
        raise LocalExecutionError("SNAPSHOT_IMAGE_INVALID", "A snapshot image is not a regular file.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    shutil.copystat(source, destination, follow_symlinks=False)
    if source.stat().st_size != destination.stat().st_size or sha256_file(source) != sha256_file(destination):
        raise LocalExecutionError("EXECUTION_IMAGE_COPY_FAILED", "A derived dataset image copy failed verification.")
    source_stat, copied_stat = source.stat(), destination.stat()
    if source_stat.st_ino and copied_stat.st_ino and (
        source_stat.st_dev,
        source_stat.st_ino,
    ) == (copied_stat.st_dev, copied_stat.st_ino):
        raise LocalExecutionError("LINKED_EXECUTION_IMAGE_REJECTED", "Derived images must be physical copies.")


def _format_number(value: float) -> str:
    if not math.isfinite(value):
        raise LocalExecutionError("YOLO_COORDINATE_INVALID", "A normalized box coordinate is not finite.")
    return f"{value:.8f}".rstrip("0").rstrip(".")


def prepare_ultralytics_dataset(
    *, snapshot_dir: Path, workspace_dir: Path, expected_snapshot_digest: str
) -> dict[str, Any]:
    """Physically derive and verify one attempt-owned YOLO dataset."""
    snapshot_dir = Path(snapshot_dir).absolute()
    workspace_dir = Path(workspace_dir).absolute()
    before = verify_snapshot_directory(snapshot_dir)
    if not before["verified"] or before["content_digest"] != expected_snapshot_digest:
        raise LocalExecutionError("SNAPSHOT_INTEGRITY_FAILED", "Snapshot integrity verification failed.")
    root = contained_path(workspace_dir, "ultralytics_dataset")
    if root.exists():
        raise LocalExecutionError("EXECUTION_DATASET_EXISTS", "The attempt dataset already exists.")
    root.mkdir(parents=True)
    split_doc = json.loads((snapshot_dir / "split_manifest.json").read_text(encoding="utf-8"))
    class_doc = json.loads((snapshot_dir / "class_map.json").read_text(encoding="utf-8"))
    class_items = sorted(class_doc.get("items") or [], key=lambda item: int(item["training_index"]))
    if [int(item["training_index"]) for item in class_items] != list(range(len(class_items))):
        raise LocalExecutionError("CLASS_MAP_INVALID", "The frozen class map is not contiguous.")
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
        image_name = f"{row['snapshot_image_id']}{suffix}"
        image_rel = Path("images") / split / image_name
        label_rel = Path("labels") / split / f"{row['snapshot_image_id']}.txt"
        destination = contained_path(root, image_rel)
        _copy_physical(source_image, destination)
        annotation_path = contained_path(snapshot_dir, row["annotation_relative_path"], must_exist=True)
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        width, height = int(annotation["width"]), int(annotation["height"])
        if width <= 0 or height <= 0:
            raise LocalExecutionError("IMAGE_DIMENSIONS_INVALID", "Canonical image dimensions are invalid.")
        lines: list[str] = []
        objects = sorted(
            annotation.get("objects") or [],
            key=lambda item: (
                int(item["class_index"]),
                list(item["bbox_xyxy_pixels"]),
                str(item.get("source_annotation_id") or ""),
            ),
        )
        seen: set[str] = set()
        for item in objects:
            class_index = int(item["class_index"])
            if class_index < 0 or class_index >= len(class_items):
                raise LocalExecutionError("CLASS_INDEX_INVALID", "A canonical class index is invalid.")
            box = [float(value) for value in item["bbox_xyxy_pixels"]]
            if len(box) != 4 or not all(math.isfinite(value) for value in box):
                raise LocalExecutionError("YOLO_COORDINATE_INVALID", "A canonical box is invalid.")
            x1, y1, x2, y2 = box
            if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1 or x2 > width or y2 > height:
                raise LocalExecutionError("YOLO_COORDINATE_INVALID", "A canonical box is outside the image.")
            normalized = (
                (x1 + x2) / (2 * width),
                (y1 + y2) / (2 * height),
                (x2 - x1) / width,
                (y2 - y1) / height,
            )
            if not all(0.0 <= value <= 1.0 for value in normalized) or normalized[2] <= 0 or normalized[3] <= 0:
                raise LocalExecutionError("YOLO_COORDINATE_INVALID", "A normalized box is invalid.")
            line = " ".join([str(class_index), *(_format_number(value) for value in normalized)])
            identity = str(item.get("source_annotation_id") or line)
            if identity in seen:
                raise LocalExecutionError("DUPLICATE_INSTANCE", "Duplicate canonical instances are rejected.")
            seen.add(identity)
            lines.append(line)
        if bool(annotation.get("negative_example")):
            if lines:
                raise LocalExecutionError("NEGATIVE_ANNOTATION_INVALID", "A confirmed-empty label is not empty.")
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
        "names": {str(item["training_index"]): str(item["name"]) for item in class_items},
    }
    data_path = contained_path(root, "data.yaml")
    data_path.write_bytes(canonical_json_bytes(data_payload))
    inventory = verify_ultralytics_dataset(root, expected, len(class_items))
    after = verify_snapshot_directory(snapshot_dir)
    if not after["verified"] or after["content_digest"] != before["content_digest"]:
        raise LocalExecutionError("SNAPSHOT_MUTATED", "Snapshot integrity changed during execution-data preparation.")
    report = {
        "schema_version": DERIVED_DATASET_SCHEMA_VERSION,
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
    report["dataset_digest"] = sha256_bytes(canonical_json_bytes(report, pretty=False))
    return report


def verify_ultralytics_dataset(
    root: Path, expected: Mapping[str, Mapping[str, Any]], class_count: int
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
        raise LocalExecutionError("EXECUTION_IMAGE_SET_INVALID", "Derived image membership is invalid.")
    if actual_labels != {str(item["label"]) for item in expected.values()}:
        raise LocalExecutionError("EXECUTION_LABEL_SET_INVALID", "Derived label membership is invalid.")
    object_count = 0
    for item in expected.values():
        label = contained_path(root, item["label"], must_exist=True)
        lines = label.read_text(encoding="utf-8").splitlines()
        if len(lines) != int(item["objects"]):
            raise LocalExecutionError("EXECUTION_LABEL_COUNT_INVALID", "Derived label counts are invalid.")
        for line in lines:
            fields = line.split()
            if len(fields) != 5:
                raise LocalExecutionError("YOLO_LABEL_INVALID", "A YOLO label line must contain five fields.")
            try:
                class_index = int(fields[0])
                values = [float(value) for value in fields[1:]]
            except ValueError as exc:
                raise LocalExecutionError("YOLO_LABEL_INVALID", "A YOLO label line is malformed.") from exc
            if class_index < 0 or class_index >= class_count:
                raise LocalExecutionError("CLASS_INDEX_INVALID", "A YOLO class index is invalid.")
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in values) or values[2] <= 0 or values[3] <= 0:
                raise LocalExecutionError("YOLO_COORDINATE_INVALID", "YOLO normalized coordinates are invalid.")
        object_count += len(lines)
    return {
        "verified": True,
        "image_count": len(actual_images),
        "label_count": len(actual_labels),
        "object_count": object_count,
    }

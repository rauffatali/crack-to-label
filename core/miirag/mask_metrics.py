"""Project-native raster IoU/Dice evaluation for MIIRAG segmentation baselines.

Ultralytics mAP is useful for instance-segmentation benchmarking, but MIIRAG also
needs pixel-level mask metrics against the original binary crack masks. This
module evaluates only the frozen validation and untouched-test memberships and
uses fixed thresholds. The untouched test split is reporting-only and must
never be used to tune thresholds or training settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from statistics import median
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image

from core.miirag.splits import DatasetSplitManifest, load_split_manifest, split_manifest_digest
from core.miirag.yolo_dataset import verify_binary_black_white_semantics


MASK_METRICS_SCHEMA_VERSION = 1
DEFAULT_CONFIDENCE_THRESHOLD = 0.25
DEFAULT_MASK_THRESHOLD = 0.5
_ALLOWED_ROLES = ("validation", "test")


def _normalise_rel(value: str) -> str:
    return str(value or "").replace("\\", "/").strip().lstrip("/")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _runtime_environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": _package_version("torch"),
        "ultralytics": _package_version("ultralytics"),
    }


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object.")
    return payload


def _mask_by_stem(semantics_report: Mapping[str, Any]) -> dict[str, str]:
    profiles = semantics_report.get("profiles")
    if not isinstance(profiles, list):
        raise ValueError("Mask semantics report must contain a profiles list.")

    mapping: dict[str, str] = {}
    for profile in profiles:
        if not isinstance(profile, Mapping):
            raise ValueError("Mask semantics profiles must be JSON objects.")
        mask_id = _normalise_rel(str(profile.get("mask", "")))
        stem = Path(mask_id).stem
        if not stem or stem in mapping:
            raise ValueError("Mask semantics report contains ambiguous or duplicate mask stems.")
        mapping[stem] = mask_id
    return mapping


def _load_verified_binary_mask(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Ground-truth mask does not exist: {path}")
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)

    black = np.all(rgb == np.array((0, 0, 0), dtype=np.uint8), axis=2)
    white = np.all(rgb == np.array((255, 255, 255), dtype=np.uint8), axis=2)
    if not np.all(black | white):
        raise ValueError(
            f"Ground-truth mask is outside the verified black/white convention: {path}"
        )
    return white


def _to_numpy(value: Any) -> np.ndarray:
    item = value
    if hasattr(item, "detach"):
        item = item.detach()
    if hasattr(item, "cpu"):
        item = item.cpu()
    if hasattr(item, "numpy"):
        item = item.numpy()
    return np.asarray(item)


def _prediction_union(
    result: Any,
    target_shape: tuple[int, int],
    *,
    mask_threshold: float,
) -> np.ndarray:
    masks = getattr(result, "masks", None)
    if masks is None or getattr(masks, "data", None) is None:
        return np.zeros(target_shape, dtype=bool)

    data = _to_numpy(masks.data)
    if data.size == 0:
        return np.zeros(target_shape, dtype=bool)
    if data.ndim == 2:
        data = data[np.newaxis, ...]
    if data.ndim != 3:
        raise ValueError(f"Predicted masks must have shape (N,H,W); got {data.shape}.")

    union = np.any(data > mask_threshold, axis=0)
    if tuple(union.shape) != tuple(target_shape):
        raise ValueError(
            "Predicted mask shape does not match the original ground-truth image. "
            f"Expected {target_shape}, got {tuple(union.shape)}. "
            "MIIRAG requests Ultralytics retina_masks=True to preserve native geometry."
        )
    return union.astype(bool, copy=False)


@dataclass(frozen=True)
class ImageMaskMetrics:
    image_id: str
    ground_truth_foreground_pixels: int
    predicted_foreground_pixels: int
    intersection_pixels: int
    union_pixels: int
    iou: float
    dice: float
    pixel_precision: float
    pixel_recall: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "ground_truth_foreground_pixels": self.ground_truth_foreground_pixels,
            "predicted_foreground_pixels": self.predicted_foreground_pixels,
            "intersection_pixels": self.intersection_pixels,
            "union_pixels": self.union_pixels,
            "iou": self.iou,
            "dice": self.dice,
            "pixel_precision": self.pixel_precision,
            "pixel_recall": self.pixel_recall,
        }


def compute_binary_mask_metrics(
    image_id: str,
    ground_truth: np.ndarray,
    predicted: np.ndarray,
) -> ImageMaskMetrics:
    truth = np.asarray(ground_truth, dtype=bool)
    pred = np.asarray(predicted, dtype=bool)
    if truth.shape != pred.shape:
        raise ValueError(
            f"Ground truth and prediction shapes differ for '{image_id}': "
            f"{truth.shape} vs {pred.shape}."
        )

    gt_pixels = int(np.count_nonzero(truth))
    pred_pixels = int(np.count_nonzero(pred))
    intersection = int(np.count_nonzero(truth & pred))
    union = int(np.count_nonzero(truth | pred))
    denominator = gt_pixels + pred_pixels

    iou = 1.0 if union == 0 else intersection / union
    dice = 1.0 if denominator == 0 else (2.0 * intersection) / denominator
    pixel_precision = (
        1.0 if pred_pixels == 0 and gt_pixels == 0
        else 0.0 if pred_pixels == 0
        else intersection / pred_pixels
    )
    pixel_recall = (
        1.0 if gt_pixels == 0 and pred_pixels == 0
        else 0.0 if gt_pixels == 0
        else intersection / gt_pixels
    )

    return ImageMaskMetrics(
        image_id=image_id,
        ground_truth_foreground_pixels=gt_pixels,
        predicted_foreground_pixels=pred_pixels,
        intersection_pixels=intersection,
        union_pixels=union,
        iou=float(iou),
        dice=float(dice),
        pixel_precision=float(pixel_precision),
        pixel_recall=float(pixel_recall),
    )


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return 0.0 if not items else float(sum(items) / len(items))


def summarise_mask_metrics(items: Sequence[ImageMaskMetrics]) -> dict[str, Any]:
    if not items:
        raise ValueError("At least one image is required to summarise mask metrics.")

    gt_total = sum(item.ground_truth_foreground_pixels for item in items)
    pred_total = sum(item.predicted_foreground_pixels for item in items)
    intersection_total = sum(item.intersection_pixels for item in items)
    union_total = sum(item.union_pixels for item in items)

    ious = [item.iou for item in items]
    dices = [item.dice for item in items]
    global_iou = 1.0 if union_total == 0 else intersection_total / union_total
    global_dice_denominator = gt_total + pred_total
    global_dice = (
        1.0
        if global_dice_denominator == 0
        else (2.0 * intersection_total) / global_dice_denominator
    )

    return {
        "image_count": len(items),
        "ground_truth_foreground_pixels": gt_total,
        "predicted_foreground_pixels": pred_total,
        "intersection_pixels": intersection_total,
        "union_pixels": union_total,
        "zero_prediction_count": sum(
            item.predicted_foreground_pixels == 0 for item in items
        ),
        "mean_iou": _mean(ious),
        "median_iou": float(median(ious)),
        "global_iou": float(global_iou),
        "mean_dice": _mean(dices),
        "median_dice": float(median(dices)),
        "global_dice": float(global_dice),
        "mean_pixel_precision": _mean(item.pixel_precision for item in items),
        "mean_pixel_recall": _mean(item.pixel_recall for item in items),
        "per_image": [item.to_dict() for item in items],
    }


@dataclass(frozen=True)
class BaselineMaskEvaluationSpec:
    dataset_root: Path
    baseline_report: Path
    split_manifest: Path
    mask_semantics_report: Path
    output_path: Path
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    mask_threshold: float = DEFAULT_MASK_THRESHOLD
    image_size: int = 640
    device: str = "cpu"
    roles: tuple[str, ...] = _ALLOWED_ROLES

    def __post_init__(self) -> None:
        if not 0.0 < self.confidence_threshold < 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")
        if not 0.0 < self.mask_threshold < 1.0:
            raise ValueError("mask_threshold must be between 0 and 1.")
        if self.image_size <= 0:
            raise ValueError("image_size must be positive.")
        if not self.roles:
            raise ValueError("At least one evaluation role is required.")
        invalid = [role for role in self.roles if role not in _ALLOWED_ROLES]
        if invalid:
            raise ValueError(
                "Raster baseline evaluation is restricted to validation/test roles; "
                f"unsupported roles: {invalid}."
            )


def _role_ids(manifest: DatasetSplitManifest, role: str) -> tuple[str, ...]:
    return manifest.validation if role == "validation" else manifest.test


def _default_model_factory(checkpoint: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - real environment dependency
        raise ImportError(
            "Ultralytics is required for V0 mask evaluation. "
            "Install the MIIRAG training dependencies first."
        ) from exc
    return YOLO(checkpoint)


def evaluate_baseline_masks(
    spec: BaselineMaskEvaluationSpec,
    *,
    model_factory: Callable[[str], Any] | None = None,
    evaluated_at: datetime | None = None,
    progress_callback: Callable[[float, str, int | None, int | None], None] | None = None,
) -> dict[str, Any]:
    dataset_root = Path(spec.dataset_root)
    if progress_callback is not None:
        progress_callback(0.0, "Preparing baseline validation evidence", None, None)
    if not dataset_root.is_dir():
        raise NotADirectoryError(f"Dataset root does not exist: {dataset_root}")

    baseline_report = _load_json(Path(spec.baseline_report), "Baseline report")
    semantics_report = _load_json(
        Path(spec.mask_semantics_report), "Mask semantics report"
    )
    manifest = load_split_manifest(spec.split_manifest)

    version_id = str(baseline_report.get("version_id", "")).strip()
    if not version_id:
        raise ValueError("Baseline report is missing version_id.")
    report_digest = str(baseline_report.get("source_split_digest", "")).strip()
    if report_digest != manifest.source_digest:
        raise ValueError(
            "Baseline report and frozen split manifest have different source digests."
        )
    assignment_digest = split_manifest_digest(manifest)
    report_assignment_digest = str(
        baseline_report.get("source_split_manifest_digest", "") or ""
    ).strip()
    if report_assignment_digest and report_assignment_digest != assignment_digest:
        raise ValueError(
            "Baseline report and frozen split manifest have different role assignments."
        )

    roles_payload = baseline_report.get("roles")
    if not isinstance(roles_payload, Mapping):
        raise ValueError("Baseline report is missing role counts.")
    for role in _ALLOWED_ROLES:
        expected = len(_role_ids(manifest, role))
        payload = roles_payload.get(role)
        if not isinstance(payload, Mapping) or int(payload.get("image_count", -1)) != expected:
            raise ValueError(
                f"Baseline report {role} count does not match frozen split manifest."
            )

    semantics_contract = verify_binary_black_white_semantics(
        semantics_report, expected_count=manifest.source_count
    )
    mask_mapping = _mask_by_stem(semantics_report)

    checkpoint_value = str(baseline_report.get("checkpoint_path", "")).strip()
    if not checkpoint_value:
        raise ValueError("Baseline report is missing checkpoint_path.")
    checkpoint_path = Path(checkpoint_value)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Baseline checkpoint does not exist: {checkpoint_path}")

    factory = model_factory or _default_model_factory
    model = factory(str(checkpoint_path))

    total_images = sum(len(_role_ids(manifest, role)) for role in spec.roles)
    processed_images = 0
    if progress_callback is not None:
        progress_callback(10.0, "Baseline model loaded", 0, total_images)

    role_reports: dict[str, Any] = {}
    for role in spec.roles:
        image_ids = _role_ids(manifest, role)
        image_paths: list[Path] = []
        gt_masks: dict[str, np.ndarray] = {}
        for image_id in image_ids:
            image_path = dataset_root / _normalise_rel(image_id)
            if not image_path.is_file():
                raise FileNotFoundError(f"Frozen split image does not exist: {image_path}")
            stem = image_path.stem
            mask_rel = mask_mapping.get(stem)
            if mask_rel is None:
                raise ValueError(f"No verified ground-truth mask found for '{image_id}'.")
            mask_path = dataset_root / mask_rel
            gt_masks[_normalise_rel(image_id)] = _load_verified_binary_mask(mask_path)
            image_paths.append(image_path)

        results = model.predict(
            source=[str(path) for path in image_paths],
            stream=True,
            conf=spec.confidence_threshold,
            imgsz=spec.image_size,
            device=spec.device,
            retina_masks=True,
            verbose=False,
        )

        per_image: list[ImageMaskMetrics] = []
        result_count = 0
        for expected_id, result in zip(image_ids, results):
            result_count += 1
            normalized_id = _normalise_rel(expected_id)
            truth = gt_masks[normalized_id]
            predicted = _prediction_union(
                result, truth.shape, mask_threshold=spec.mask_threshold
            )
            per_image.append(
                compute_binary_mask_metrics(normalized_id, truth, predicted)
            )
            processed_images += 1
            if progress_callback is not None:
                fraction = processed_images / max(1, total_images)
                progress_callback(
                    10.0 + 85.0 * fraction,
                    f"Evaluating baseline {role} images",
                    processed_images,
                    total_images,
                )
        if result_count != len(image_ids):
            raise RuntimeError(
                f"Model returned {result_count} results for {len(image_ids)} {role} images."
            )

        role_reports[role] = summarise_mask_metrics(per_image)

    ultralytics_reference = {
        "validation": dict(baseline_report.get("validation_metrics", {})),
        "test": dict(baseline_report.get("untouched_test_metrics", {})),
    }

    report = {
        "schema_version": MASK_METRICS_SCHEMA_VERSION,
        "version_id": version_id,
        "model_family": str(baseline_report.get("model_family", "")),
        "adapter_id": str(baseline_report.get("adapter_id", "")),
        "evaluated_at": (evaluated_at or datetime.now(timezone.utc)).isoformat(),
        "dataset_root": str(dataset_root),
        "source_count": manifest.source_count,
        "source_split_digest": manifest.source_digest,
        "source_split_manifest_digest": assignment_digest,
        "baseline_report": str(spec.baseline_report),
        "baseline_report_sha256": _sha256_file(Path(spec.baseline_report)),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "mask_semantics": semantics_contract,
        "prediction_policy": {
            "confidence_threshold": spec.confidence_threshold,
            "mask_threshold": spec.mask_threshold,
            "image_size": spec.image_size,
            "device": spec.device,
            "retina_masks": True,
            "threshold_selection": (
                "Fixed before untouched-test evaluation; the test split is reporting-only "
                "and must not be used for threshold tuning."
            ),
        },
        "roles_evaluated": list(spec.roles),
        "roles": role_reports,
        "ultralytics_reference_metrics": {
            role: ultralytics_reference[role] for role in spec.roles
        },
        "runtime_environment": _runtime_environment(),
    }

    destination = Path(spec.output_path)
    if destination.exists():
        raise FileExistsError(
            f"Mask metrics report already exists at '{destination}'. "
            "Use a new path or remove the disposable previous report explicitly."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(destination)
    if progress_callback is not None:
        progress_callback(100.0, "Baseline validation evidence ready", total_images, total_images)
    return report

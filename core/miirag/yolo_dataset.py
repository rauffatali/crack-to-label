"""Prepare a frozen MIIRAG baseline dataset for Ultralytics YOLO segmentation.

The source archive remains untouched. Besides producing the deterministic YOLO
view, Task Barbosa records a per-image vectorization audit so semantic binary
masks cannot silently turn into fragmented instance targets without evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from core.miirag.splits import DatasetSplitManifest


YOLO_DATASET_SCHEMA_VERSION = 1
VECTORIZATION_AUDIT_SCHEMA_VERSION = 1
TINY_COMPONENT_PIXELS = 16
HIGH_FRAGMENTATION_COMPONENTS = 5
_ROLE_TO_DIR = {"train": "train", "validation": "val", "test": "test"}
_BLACK = (0, 0, 0)
_WHITE = (255, 255, 255)


def _normalise_rel(value: str) -> str:
    return str(value or "").replace("\\", "/").strip().lstrip("/")


def mask_semantics_digest(report: Mapping[str, Any]) -> str:
    profiles = report.get("profiles")
    if not isinstance(profiles, list):
        raise ValueError("Mask semantics report must contain a profiles list.")
    rows: list[dict[str, Any]] = []
    for profile in sorted(profiles, key=lambda item: _normalise_rel(item.get("mask", ""))):
        colors = profile.get("colors")
        if not isinstance(colors, list):
            raise ValueError("Every mask semantics profile must contain colors.")
        rows.append({
            "mask": _normalise_rel(profile.get("mask", "")),
            "mode": str(profile.get("mode", "")),
            "size": [int(item) for item in profile.get("size", [])],
            "background_value": profile.get("background_value"),
            "colors": sorted([
                {"value": color.get("value"), "pixel_count": int(color.get("pixel_count", -1))}
                for color in colors
            ], key=lambda item: json.dumps(item["value"], sort_keys=True)),
        })
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_binary_black_white_semantics(report: Mapping[str, Any], *, expected_count: int | None = None) -> dict[str, str]:
    summary = report.get("summary")
    profiles = report.get("profiles")
    if not isinstance(summary, Mapping) or not isinstance(profiles, list):
        raise ValueError("Mask semantics report must contain summary and profiles.")
    if not bool(summary.get("ready_for_conversion")):
        raise ValueError("Mask semantics report is not marked ready_for_conversion.")
    mask_count = int(summary.get("mask_count", -1))
    profiled_count = int(summary.get("profiled_count", -1))
    if mask_count <= 0 or profiled_count != mask_count or len(profiles) != mask_count:
        raise ValueError("Mask count, profiled count, and profile inventory must agree.")
    if expected_count is not None and mask_count != expected_count:
        raise ValueError(f"Mask semantics count {mask_count} does not match split source count {expected_count}.")
    seen_masks: set[str] = set()
    for profile in profiles:
        mask_id = _normalise_rel(profile.get("mask", ""))
        if not mask_id or mask_id in seen_masks:
            raise ValueError("Mask semantics profiles must contain unique non-empty mask paths.")
        seen_masks.add(mask_id)
        if str(profile.get("mode", "")) != "RGB":
            raise ValueError(f"Mask '{mask_id}' is not RGB.")
        if int(profile.get("unique_color_count", -1)) != 2:
            raise ValueError(f"Mask '{mask_id}' is not binary.")
        if tuple(profile.get("background_value", [])) != _BLACK:
            raise ValueError(f"Mask '{mask_id}' does not use black background.")
        colors = profile.get("colors")
        if not isinstance(colors, list) or len(colors) != 2:
            raise ValueError(f"Mask '{mask_id}' does not contain exactly two color entries.")
        values = {tuple(color.get("value", [])) for color in colors if isinstance(color, Mapping)}
        if values != {_BLACK, _WHITE}:
            raise ValueError(f"Mask '{mask_id}' is not encoded as black/white RGB.")
    return {"background": "[0,0,0]", "foreground": "[255,255,255]", "semantics_digest": mask_semantics_digest(report)}


def _mask_by_stem(report: Mapping[str, Any]) -> dict[str, str]:
    profiles = report.get("profiles")
    if not isinstance(profiles, list):
        raise ValueError("Mask semantics report must contain profiles.")
    mapping: dict[str, str] = {}
    for profile in profiles:
        mask_id = _normalise_rel(profile.get("mask", ""))
        stem = Path(mask_id).stem
        if not stem or stem in mapping:
            raise ValueError("Mask semantics contain ambiguous or duplicate stems.")
        mapping[stem] = mask_id
    return mapping


def _load_binary_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    black = np.all(rgb == np.array(_BLACK, dtype=np.uint8), axis=2)
    white = np.all(rgb == np.array(_WHITE, dtype=np.uint8), axis=2)
    if not np.all(black | white):
        raise ValueError(f"Mask contains colors outside verified black/white convention: {path}")
    return white.astype(np.uint8)


def _cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise ImportError("OpenCV is required for MIIRAG mask vectorization and QA.") from exc
    return cv2


def _extract_external_contours(binary_mask: np.ndarray) -> list[np.ndarray]:
    cv2 = _cv2()
    contours_info = cv2.findContours(binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = contours_info[0] if len(contours_info) == 2 else contours_info[1]
    return [contour.reshape(-1, 2) for contour in contours if contour is not None]


def _component_pixel_areas(binary_mask: np.ndarray) -> tuple[int, ...]:
    cv2 = _cv2()
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return ()
    return tuple(sorted((int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, count)), reverse=True))


def _normalised_polygon(points: np.ndarray, width: int, height: int) -> list[float]:
    if width <= 0 or height <= 0:
        raise ValueError("Mask width and height must be positive.")
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Contour points must have shape (N, 2).")
    result: list[float] = []
    for x, y in points:
        result.extend([min(1.0, max(0.0, float(x) / float(width))), min(1.0, max(0.0, float(y) / float(height)))])
    return result


def _rasterize_contours(binary_mask: np.ndarray, contours: Sequence[np.ndarray]) -> np.ndarray:
    cv2 = _cv2()
    raster = np.zeros_like(binary_mask, dtype=np.uint8)
    usable = [np.asarray(contour, dtype=np.int32).reshape(-1, 1, 2) for contour in contours if len(contour) >= 3]
    if usable:
        cv2.fillPoly(raster, usable, 1)
    return raster


def _polygon_iou(binary_mask: np.ndarray, contours: Sequence[np.ndarray]) -> float:
    raster = _rasterize_contours(binary_mask, contours)
    truth = binary_mask.astype(bool)
    pred = raster.astype(bool)
    union = int(np.count_nonzero(truth | pred))
    return 1.0 if union == 0 else int(np.count_nonzero(truth & pred)) / union


@dataclass(frozen=True)
class ConvertedMask:
    lines: tuple[str, ...]
    usable_contours: int
    dropped_contours: int
    polygon_iou: float
    source_foreground_pixels: int
    reconstructed_foreground_pixels: int
    foreground_retained_pixels: int
    retained_foreground_ratio: float
    reconstructed_area_ratio: float
    component_pixel_areas: tuple[int, ...]
    tiny_component_count: int

    @property
    def component_count(self) -> int:
        return len(self.component_pixel_areas)

    @property
    def high_fragmentation(self) -> bool:
        return self.component_count >= HIGH_FRAGMENTATION_COMPONENTS


def convert_binary_mask_to_yolo(binary_mask: np.ndarray, *, class_id: int = 0) -> ConvertedMask:
    """Convert one semantic mask into YOLO polygons and quantify information loss."""
    if binary_mask.ndim != 2:
        raise ValueError("binary_mask must be a 2D array.")
    height, width = binary_mask.shape
    contours = _extract_external_contours(binary_mask)
    lines: list[str] = []
    usable: list[np.ndarray] = []
    dropped = 0
    for contour in contours:
        if len(contour) < 3:
            dropped += 1
            continue
        coords = _normalised_polygon(contour, width, height)
        if len(coords) < 6:
            dropped += 1
            continue
        usable.append(contour)
        lines.append(f"{class_id} " + " ".join(f"{value:.8f}" for value in coords))
    raster = _rasterize_contours(binary_mask, usable)
    truth = binary_mask.astype(bool)
    pred = raster.astype(bool)
    source_pixels = int(np.count_nonzero(truth))
    reconstructed_pixels = int(np.count_nonzero(pred))
    retained_pixels = int(np.count_nonzero(truth & pred))
    retention = retained_pixels / source_pixels if source_pixels else 1.0
    area_ratio = reconstructed_pixels / source_pixels if source_pixels else (1.0 if reconstructed_pixels == 0 else float("inf"))
    union = int(np.count_nonzero(truth | pred))
    component_areas = _component_pixel_areas(binary_mask)
    return ConvertedMask(
        lines=tuple(lines), usable_contours=len(usable), dropped_contours=dropped,
        polygon_iou=1.0 if union == 0 else retained_pixels / union,
        source_foreground_pixels=source_pixels,
        reconstructed_foreground_pixels=reconstructed_pixels,
        foreground_retained_pixels=retained_pixels,
        retained_foreground_ratio=retention,
        reconstructed_area_ratio=area_ratio,
        component_pixel_areas=component_areas,
        tiny_component_count=sum(area < TINY_COMPONENT_PIXELS for area in component_areas),
    )


def _link_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def _yaml_quote(path: Path) -> str:
    value = path.resolve().as_posix().replace("'", "''")
    return f"'{value}'"


def prepare_yolo_segmentation_dataset(dataset_path: str | Path, split_manifest: DatasetSplitManifest, semantics_report: Mapping[str, Any], output_dir: str | Path, *, class_name: str = "crack", overwrite: bool = False) -> dict[str, Any]:
    root = Path(dataset_path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {root}")
    output = Path(output_dir).expanduser().resolve()
    if output == root:
        raise ValueError("Output directory must not be the dataset root.")
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists at '{output}'. Use a new versioned path or --overwrite.")
        shutil.rmtree(output)
    semantics = verify_binary_black_white_semantics(semantics_report, expected_count=split_manifest.source_count)
    masks = _mask_by_stem(semantics_report)
    if len(masks) != split_manifest.source_count:
        raise ValueError("Mask semantics inventory does not match frozen split size.")
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)
    split_payload = {"train": split_manifest.train, "validation": split_manifest.validation, "test": split_manifest.test}
    role_summaries: dict[str, Any] = {}
    linkage_counts = {"hardlink": 0, "copy": 0}
    audit_rows: list[dict[str, Any]] = []
    all_ious: list[float] = []
    all_retention: list[float] = []
    total_segments = total_dropped = total_components = total_tiny = 0
    try:
        for role, image_ids in split_payload.items():
            yolo_role = _ROLE_TO_DIR[role]
            image_dir, label_dir = temporary / "images" / yolo_role, temporary / "labels" / yolo_role
            image_dir.mkdir(parents=True, exist_ok=True); label_dir.mkdir(parents=True, exist_ok=True)
            role_rows: list[dict[str, Any]] = []
            for image_id in image_ids:
                image_rel = _normalise_rel(image_id); image_path = root / image_rel
                if not image_path.is_file(): raise FileNotFoundError(f"Frozen split image is missing: {image_path}")
                stem = Path(image_rel).stem; mask_rel = masks.get(stem)
                if mask_rel is None: raise ValueError(f"No verified mask semantics entry matches '{image_rel}'.")
                mask_path = root / mask_rel
                if not mask_path.is_file(): raise FileNotFoundError(f"Verified mask is missing: {mask_path}")
                conversion = convert_binary_mask_to_yolo(_load_binary_mask(mask_path))
                linkage_counts[_link_or_copy(image_path, image_dir / Path(image_rel).name)] += 1
                text = "\n".join(conversion.lines)
                (label_dir / f"{stem}.txt").write_text(text + ("\n" if text else ""), encoding="utf-8")
                row = {
                    "role": role, "image": image_rel, "mask": mask_rel,
                    "usable_contours": conversion.usable_contours, "dropped_contours": conversion.dropped_contours,
                    "component_count": conversion.component_count, "tiny_component_count": conversion.tiny_component_count,
                    "high_fragmentation": conversion.high_fragmentation, "component_pixel_areas": list(conversion.component_pixel_areas),
                    "source_foreground_pixels": conversion.source_foreground_pixels,
                    "reconstructed_foreground_pixels": conversion.reconstructed_foreground_pixels,
                    "foreground_retained_pixels": conversion.foreground_retained_pixels,
                    "retained_foreground_ratio": conversion.retained_foreground_ratio,
                    "reconstructed_area_ratio": conversion.reconstructed_area_ratio, "polygon_iou": conversion.polygon_iou,
                }
                role_rows.append(row); audit_rows.append(row); all_ious.append(conversion.polygon_iou); all_retention.append(conversion.retained_foreground_ratio)
                total_segments += conversion.usable_contours; total_dropped += conversion.dropped_contours; total_components += conversion.component_count; total_tiny += conversion.tiny_component_count
            role_ious = [row["polygon_iou"] for row in role_rows]; role_retention = [row["retained_foreground_ratio"] for row in role_rows]
            role_summaries[role] = {
                "image_count": len(image_ids), "segment_count": sum(row["usable_contours"] for row in role_rows),
                "component_count": sum(row["component_count"] for row in role_rows), "tiny_component_count": sum(row["tiny_component_count"] for row in role_rows),
                "high_fragmentation_image_count": sum(bool(row["high_fragmentation"]) for row in role_rows),
                "dropped_contour_count": sum(row["dropped_contours"] for row in role_rows),
                "polygon_iou_min": min(role_ious) if role_ious else None, "polygon_iou_mean": sum(role_ious) / len(role_ious) if role_ious else None,
                "foreground_retention_min": min(role_retention) if role_retention else None, "foreground_retention_mean": sum(role_retention) / len(role_retention) if role_retention else None,
            }
        data_yaml = "\n".join([f"path: {_yaml_quote(temporary)}", "train: images/train", "val: images/val", "test: images/test", "names:", f"  0: {class_name}", ""])
        (temporary / "data.yaml").write_text(data_yaml, encoding="utf-8")
        vectorization_audit = {
            "schema_version": VECTORIZATION_AUDIT_SCHEMA_VERSION, "tiny_component_pixels": TINY_COMPONENT_PIXELS,
            "high_fragmentation_components": HIGH_FRAGMENTATION_COMPONENTS, "image_count": len(audit_rows),
            "source_component_count": total_components, "generated_instance_count": total_segments, "tiny_component_count": total_tiny,
            "high_fragmentation_image_count": sum(bool(row["high_fragmentation"]) for row in audit_rows),
            "instances_per_image": total_segments / len(audit_rows) if audit_rows else 0.0,
            "polygon_iou_min": min(all_ious) if all_ious else None, "polygon_iou_mean": sum(all_ious) / len(all_ious) if all_ious else None,
            "foreground_retention_min": min(all_retention) if all_retention else None, "foreground_retention_mean": sum(all_retention) / len(all_retention) if all_retention else None,
            "semantic_to_instance_warning": total_segments > len(audit_rows), "images": audit_rows,
        }
        report = {
            "schema_version": YOLO_DATASET_SCHEMA_VERSION, "source_split_digest": split_manifest.source_digest, "source_count": split_manifest.source_count,
            "class_names": [class_name], "mask_semantics": semantics, "roles": role_summaries, "linkage": linkage_counts,
            "total_segment_count": total_segments, "total_dropped_contour_count": total_dropped,
            "polygon_iou": {"min": min(all_ious) if all_ious else None, "mean": sum(all_ious) / len(all_ious) if all_ious else None},
            "vectorization_audit": vectorization_audit,
        }
        (temporary / "preparation_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (temporary / "vectorization_audit.json").write_text(json.dumps(vectorization_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (temporary / "data.yaml").write_text(data_yaml.replace(_yaml_quote(temporary), _yaml_quote(output), 1), encoding="utf-8")
        temporary.replace(output)
        return report
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

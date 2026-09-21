"""Bridge successful app exports into Trainer's canonical app-output metadata.

The export files themselves remain app output; they are never reclassified as
source-dataset annotations. Registration only creates Trainer content records,
so the existing explicit approval gate still decides whether a candidate is
selectable for training.
"""

from __future__ import annotations

from functools import wraps
import logging
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)


def _image_size(dataset_root: Path, rel_path: str) -> tuple[int, int]:
    """Return the displayed image size used by annotation coordinates.

    Keep image/core imports lazy so importing the FastAPI app does not make this
    optional export-to-Trainer bridge a new backend startup dependency.
    """
    from PIL import Image

    from core.io.image import exif_transpose

    with Image.open(dataset_root / rel_path) as raw:
        corrected = exif_transpose(raw)
        try:
            return int(corrected.width), int(corrected.height)
        finally:
            if corrected is not raw:
                corrected.close()


def _reviewed_annotation(
    *,
    boxes: Iterable[Iterable[float]],
    box_labels: Iterable[str],
    polygons: Iterable[Iterable[Iterable[float]]],
    polygon_labels: Iterable[str],
) -> Any:
    """Build metadata for an export that passed the Sync review gate.

    ``POST /api/export/sync`` already invokes the exporter with
    ``export_block_on_unresolved_review=True``. A successful Sync therefore
    represents resolved content, but it is *not* training approval. Marking the
    content as reviewed makes the existing Trainer "Approve" action available;
    no approval manifest is created here.
    """
    from core.state.app import ImageAnnotation

    raw_box_labels = [str(value or "") for value in box_labels]
    box_values: list[list[float]] = []
    box_label_values: list[str] = []
    for index, box in enumerate(boxes):
        values = list(box)
        if len(values) < 4:
            continue
        box_values.append([float(value) for value in values[:4]])
        box_label_values.append(
            raw_box_labels[index] if index < len(raw_box_labels) else ""
        )

    raw_polygon_labels = [str(value or "") for value in polygon_labels]
    polygon_values: list[list[list[float]]] = []
    polygon_label_values: list[str] = []
    for index, polygon in enumerate(polygons):
        points = [
            [float(point[0]), float(point[1])]
            for point in polygon
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        if len(points) < 3:
            continue
        polygon_values.append(points)
        polygon_label_values.append(
            raw_polygon_labels[index] if index < len(raw_polygon_labels) else ""
        )

    annotation = ImageAnnotation(
        boxes=box_values,
        labels=box_label_values,
        polygons=polygon_values,
        polygon_labels=polygon_label_values,
        box_needs_review=[False] * len(box_values),
        polygon_needs_review=[False] * len(polygon_values),
        box_review_status=["reviewed"] * len(box_values),
        polygon_review_status=["reviewed"] * len(polygon_values),
    )
    annotation.ensure_label_lengths()
    # ``ensure_label_lengths`` can fill missing status arrays using model
    # defaults. Reassert the successful-Sync review state after normalization.
    annotation.box_needs_review = [False] * len(annotation.boxes or [])
    annotation.polygon_needs_review = [False] * len(annotation.polygons or [])
    annotation.box_review_status = ["reviewed"] * len(annotation.boxes or [])
    annotation.polygon_review_status = ["reviewed"] * len(annotation.polygons or [])
    return annotation


_SUPPORTED_DISCOVERY_PRIORITY = (
    "YOLO_SEG",
    "COCO_SEG",
    "YOLO_BBOX",
    "VOC",
    "COCO",
)


def _annotation_from_existing_output(
    *,
    dataset_root: Path,
    rel_path: str,
    class_labels: Sequence[str],
    output_files: Mapping[str, tuple[str, str]],
) -> Any | None:
    """Load one deterministic Trainer-supported representation from /output.

    Legacy app output can predate Trainer content metadata.  Prefer segmentation
    geometry when it exists because Trainer can use polygons directly for
    segmentation and can deterministically derive detection boxes from them.
    Otherwise fall back to one explicit-box representation.  Choosing one
    representation family avoids stacking stale duplicate export formats that
    may have been generated at different times.
    """
    from core.io.data_loader import (
        load_coco_annotations,
        load_voc_annotations,
        load_yolo_annotations,
    )

    chosen = next(
        (name for name in _SUPPORTED_DISCOVERY_PRIORITY if name in output_files),
        None,
    )
    if chosen is None:
        return None

    width, height = _image_size(dataset_root, rel_path)
    if width <= 0 or height <= 0:
        return None

    path = str(output_files[chosen][0])
    labels = [str(value or "").strip() for value in class_labels]
    boxes: list[list[float]] = []
    box_labels: list[str] = []
    polygons: list = []
    polygon_labels: list[str] = []

    if chosen == "YOLO_SEG":
        _, _, loaded_polygons, loaded_polygon_labels = load_yolo_annotations(
            path,
            width,
            height,
            labels,
            labels_from_dataset=bool(labels),
        )
        polygons = list(loaded_polygons or [])
        polygon_labels = [str(value or "") for value in (loaded_polygon_labels or [])]
    elif chosen == "YOLO_BBOX":
        loaded_boxes, loaded_labels, _, _ = load_yolo_annotations(
            path,
            width,
            height,
            labels,
            labels_from_dataset=bool(labels),
        )
        boxes = [list(box) for box in (loaded_boxes or [])]
        box_labels = [str(value or "") for value in (loaded_labels or [])]
    elif chosen == "COCO_SEG":
        _, _, loaded_polygons, loaded_polygon_labels = load_coco_annotations(
            path,
            rel_path,
            include_segmentation_bboxes=False,
        )
        polygons = list(loaded_polygons or [])
        polygon_labels = [str(value or "") for value in (loaded_polygon_labels or [])]
    elif chosen == "COCO":
        loaded_boxes, loaded_labels, _, _ = load_coco_annotations(
            path,
            rel_path,
            include_segmentation_bboxes=False,
        )
        boxes = [list(box) for box in (loaded_boxes or [])]
        box_labels = [str(value or "") for value in (loaded_labels or [])]
    elif chosen == "VOC":
        loaded_boxes, loaded_labels, _, _ = load_voc_annotations(path)
        boxes = [list(box) for box in (loaded_boxes or [])]
        box_labels = [str(value or "") for value in (loaded_labels or [])]

    if not boxes and not polygons:
        return None

    return _reviewed_annotation(
        boxes=boxes,
        box_labels=box_labels,
        polygons=polygons,
        polygon_labels=polygon_labels,
    )


def reconcile_existing_app_outputs_for_training(
    *,
    dataset_path: str,
    image_files: Sequence[str],
    class_labels: Sequence[str],
) -> int:
    """Backfill missing Trainer metadata from valid pre-existing app output.

    This is deliberately *missing-record only*.  A canonical record written by
    Save or Sync remains authoritative, including an intentional saved-empty
    record.  No approval manifest is created or changed here.

    Returns the number of canonical content records created.
    """
    from core.io.data_loader import find_output_annotation_files
    from core.trainer.readiness import (
        content_record_path,
        normalize_rel_path,
        write_content_record,
    )

    dataset_root = Path(dataset_path)
    labels = [str(value or "").strip() for value in class_labels]
    directory_cache: dict[str, frozenset[str]] = {}
    registered = 0

    for raw_rel_path in image_files:
        rel_path = normalize_rel_path(str(raw_rel_path))

        # Never resurrect stale files over canonical Save semantics.  This also
        # preserves explicit saved-empty records.
        if content_record_path(dataset_root, rel_path).is_file():
            continue

        output_files = find_output_annotation_files(
            rel_path,
            dataset_path,
            directory_cache=directory_cache,
        )
        if not output_files:
            continue

        try:
            annotation = _annotation_from_existing_output(
                dataset_root=dataset_root,
                rel_path=rel_path,
                class_labels=labels,
                output_files=output_files,
            )
        except Exception:
            logger.warning(
                "Could not reconcile existing app output for '%s'.",
                rel_path,
                exc_info=True,
            )
            continue
        if annotation is None:
            continue

        write_content_record(dataset_root, rel_path, annotation, labels)
        registered += 1

    return registered


def register_synced_yolo_outputs_for_training(
    *,
    dataset_path: str,
    image_files: Sequence[str],
    class_labels: Sequence[str],
    include_bbox: bool,
    include_segmentation: bool,
) -> int:
    """Write canonical Trainer content records for successful YOLO exports.

    Returns the number of image records written. Existing approval manifests
    are deliberately untouched: if exported bytes change, the new content digest
    naturally makes a prior approval stale until a human approves the new state.
    """
    if not include_bbox and not include_segmentation:
        return 0

    # These dependencies are needed only when a successful YOLO Sync actually
    # reaches registration. Keeping them lazy preserves the backend's existing
    # degraded-mode startup behavior when optional export/core dependencies are
    # unavailable.
    from core.io.data_loader import find_output_annotation_files, load_yolo_annotations
    from core.trainer.readiness import normalize_rel_path, write_content_record

    dataset_root = Path(dataset_path)
    labels = [str(value or "").strip() for value in class_labels]
    registered = 0

    for raw_rel_path in image_files:
        # Use the same bounded image identity accepted by Trainer metadata.
        # Reject traversal before opening either the image or generated output.
        rel_path = normalize_rel_path(str(raw_rel_path))
        output_files = find_output_annotation_files(rel_path, dataset_path)
        has_bbox = include_bbox and "YOLO_BBOX" in output_files
        has_seg = include_segmentation and "YOLO_SEG" in output_files
        if not has_bbox and not has_seg:
            continue

        width, height = _image_size(dataset_root, rel_path)
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Could not determine image size for '{rel_path}'.")

        boxes: list[list[float]] = []
        box_labels: list[str] = []
        polygons: list = []
        polygon_labels: list[str] = []

        if has_bbox:
            bbox_path = output_files["YOLO_BBOX"][0]
            loaded_boxes, loaded_labels, _, _ = load_yolo_annotations(
                bbox_path,
                width,
                height,
                labels,
                labels_from_dataset=bool(labels),
            )
            boxes = [list(box) for box in (loaded_boxes or [])]
            box_labels = [str(value or "") for value in (loaded_labels or [])]

        if has_seg:
            seg_path = output_files["YOLO_SEG"][0]
            _, _, loaded_polygons, loaded_polygon_labels = load_yolo_annotations(
                seg_path,
                width,
                height,
                labels,
                labels_from_dataset=bool(labels),
            )
            polygons = list(loaded_polygons or [])
            polygon_labels = [
                str(value or "") for value in (loaded_polygon_labels or [])
            ]

        annotation = _reviewed_annotation(
            boxes=boxes,
            box_labels=box_labels,
            polygons=polygons,
            polygon_labels=polygon_labels,
        )
        write_content_record(dataset_root, rel_path, annotation, labels)
        registered += 1

    return registered


def install_export_training_registration(export_module: Any) -> None:
    """Install the Sync→Trainer handoff around the web export module once.

    The core exporter remains generic. The web orchestration layer adds Trainer
    metadata only after every requested export part has succeeded. A metadata
    failure is appended to the export results so the existing job UI reports a
    real failure instead of silently leaving an undiscoverable training export.

    The web export module deliberately remains importable when optional export
    dependencies are unavailable. In that degraded mode there is no callable
    ``sync_dataset_exports`` to wrap, so installation must be a no-op rather
    than turning an optional capability failure into a backend startup failure.
    """
    current_object = getattr(export_module, "sync_dataset_exports", None)
    if not callable(current_object):
        logger.warning(
            "Trainer export registration was not installed because Sync export is unavailable."
        )
        return
    current: Callable[..., Any] = current_object
    if bool(getattr(current, "_trainer_registration_installed", False)):
        return

    @wraps(current)
    def wrapped(*args: Any, **kwargs: Any):
        results = list(current(*args, **kwargs))
        if any(not bool(item[1]) for item in results):
            return results

        include_bbox = bool(kwargs.get("export_yolo_bbox", False))
        include_segmentation = bool(kwargs.get("export_yolo_seg", False))
        if not include_bbox and not include_segmentation:
            return results

        try:
            count = register_synced_yolo_outputs_for_training(
                dataset_path=str(kwargs["dataset_path"]),
                image_files=list(kwargs.get("image_files") or []),
                class_labels=list(kwargs.get("class_labels") or []),
                include_bbox=include_bbox,
                include_segmentation=include_segmentation,
            )
            logger.info(
                "Registered %d synced YOLO image(s) as Trainer app output.",
                count,
            )
        except Exception as exc:
            logger.exception("Could not register synced YOLO output with Trainer")
            results.append(("trainer_app_output_registration", False, exc))
        return results

    wrapped._trainer_registration_installed = True  # type: ignore[attr-defined]
    export_module.sync_dataset_exports = wrapped

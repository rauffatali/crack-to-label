"""Materialize frozen MIIRAG feedback into a YOLO segmentation dataset.

The builder consumes only feedback records referenced by one immutable frozen
batch and one verified train/validation split manifest. Final human-validated
polygon geometry becomes the supervised target. Validated empty annotations and
rejected proposals are legitimate negative segmentation examples and are
materialized as empty YOLO label files.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

from PIL import Image, ImageOps

from .domain import FeedbackRecord
from .feedback_split import FeedbackSplitManifest
from .proposals import AnnotationSnapshot
from .store import FeedbackStore, FrozenFeedbackBatch


FEEDBACK_YOLO_DATASET_SCHEMA_VERSION = 1


def _normalise_rel(value: str) -> str:
    return str(value or "").replace("\\", "/").strip().lstrip("/")


def _polygon_area(points: Sequence[Sequence[float]]) -> float:
    if len(points) < 3:
        return 0.0
    total = 0.0
    for index, point in enumerate(points):
        x1, y1 = float(point[0]), float(point[1])
        x2, y2 = float(points[(index + 1) % len(points)][0]), float(points[(index + 1) % len(points)][1])
        total += x1 * y2 - x2 * y1
    return abs(total) * 0.5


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


def _class_id(label: str, class_names: Sequence[str]) -> int:
    names = [str(item).strip() for item in class_names]
    if not names or any(not item for item in names):
        raise ValueError("class_names must contain non-empty labels.")
    cleaned = str(label or "").strip()
    if not cleaned and len(names) == 1:
        return 0
    lookup = {name.casefold(): index for index, name in enumerate(names)}
    try:
        return lookup[cleaned.casefold()]
    except KeyError as exc:
        raise ValueError(f"Feedback polygon label '{cleaned}' is not in class_names={names}.") from exc


def _recover_blank_polygon_labels(
    record: FeedbackRecord,
    snapshot: AnnotationSnapshot,
    class_names: Sequence[str],
) -> AnnotationSnapshot:
    """Repair legacy capture records only when their class can be inferred safely.

    Older Human Loop captures could persist polygon geometry with an empty label
    while retaining the same class on the companion box or the model proposal.
    Multi-class data must never guess a class. We therefore repair a blank label
    only when index-aligned evidence or all available non-empty evidence agrees
    on exactly one valid dataset class.
    """

    if not snapshot.polygons or all(str(label or "").strip() for label in snapshot.polygon_labels):
        return snapshot

    valid = {str(name).strip().casefold(): str(name).strip() for name in class_names if str(name).strip()}
    reference = AnnotationSnapshot.from_dict(dict(record.initial_proposal or {}))
    before_raw = dict(record.metadata or {}).get("before_annotation")
    before = AnnotationSnapshot.from_dict(dict(before_raw)) if isinstance(before_raw, Mapping) else AnnotationSnapshot()

    def accepted(value: str | None) -> str | None:
        cleaned = str(value or "").strip()
        return valid.get(cleaned.casefold()) if cleaned else None

    all_evidence: set[str] = set()
    for value in (
        *snapshot.box_labels,
        *reference.box_labels,
        *reference.polygon_labels,
        *before.box_labels,
        *before.polygon_labels,
    ):
        resolved = accepted(value)
        if resolved:
            all_evidence.add(resolved)

    recovered = list(snapshot.polygon_labels)
    for index, raw in enumerate(recovered):
        if str(raw or "").strip():
            continue

        candidates: set[str] = set()
        if len(snapshot.boxes) == len(snapshot.polygons) and index < len(snapshot.box_labels):
            resolved = accepted(snapshot.box_labels[index])
            if resolved:
                candidates.add(resolved)
        if len(reference.polygons) == len(snapshot.polygons) and index < len(reference.polygon_labels):
            resolved = accepted(reference.polygon_labels[index])
            if resolved:
                candidates.add(resolved)
        # Automatic Human Loop capture persists the pre-inference annotation.
        # When polygon cardinality is unchanged, index-aligned class evidence
        # from that immutable snapshot is safe to reuse for a blank saved label.
        if len(before.polygons) == len(snapshot.polygons) and index < len(before.polygon_labels):
            resolved = accepted(before.polygon_labels[index])
            if resolved:
                candidates.add(resolved)

        if len(candidates) == 1:
            recovered[index] = next(iter(candidates))
        elif not candidates and len(all_evidence) == 1:
            recovered[index] = next(iter(all_evidence))

    return AnnotationSnapshot.from_geometry(
        boxes=snapshot.boxes,
        box_labels=snapshot.box_labels,
        polygons=snapshot.polygons,
        polygon_labels=recovered,
    )


def _yolo_lines(
    snapshot: AnnotationSnapshot,
    *,
    width: int,
    height: int,
    class_names: Sequence[str],
) -> tuple[str, ...]:
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")
    if not snapshot.polygons:
        # YOLO accepts an empty label file as a negative image. This is required
        # for Human Loop reviews where the model correctly predicts no crack.
        return ()

    lines: list[str] = []
    for polygon_index, (polygon, label) in enumerate(zip(snapshot.polygons, snapshot.polygon_labels), start=1):
        if _polygon_area(polygon) <= 0.0:
            raise ValueError(f"Feedback polygon {polygon_index} has zero area.")
        values: list[float] = []
        for point in polygon:
            x, y = float(point[0]), float(point[1])
            if x < 0 or y < 0 or x > width or y > height:
                raise ValueError(
                    f"Feedback polygon {polygon_index} contains a point outside the image bounds {width}x{height}: ({x}, {y})."
                )
            values.extend([x / float(width), y / float(height)])
        class_id = _class_id(label, class_names)
        payload = " ".join(f"{value:.8f}" for value in values)
        lines.append(f"{class_id} {payload}")
    return tuple(lines)


def _records_for_batch(feedback_store: FeedbackStore, batch: FrozenFeedbackBatch) -> dict[str, FeedbackRecord]:
    all_records = feedback_store.records(batch.model_version)
    by_session = {record.feedback_session_id: record for record in all_records}
    if len(by_session) != len(all_records):
        raise ValueError("Feedback history contains duplicate session IDs.")
    missing = [session_id for session_id in batch.feedback_session_ids if session_id not in by_session]
    if missing:
        raise ValueError("Frozen feedback batch references missing records: " + ", ".join(missing))

    selected: dict[str, FeedbackRecord] = {}
    for session_id in batch.feedback_session_ids:
        record = by_session[session_id]
        if record.model_version != batch.model_version:
            raise ValueError(f"Feedback session '{session_id}' belongs to a different model version.")
        record.training_annotation
        selected[session_id] = record
    return selected


def _destination_names(records: Mapping[str, FeedbackRecord]) -> dict[str, str]:
    basenames = [Path(_normalise_rel(record.image_id)).name for record in records.values()]
    counts = Counter(basenames)
    result: dict[str, str] = {}
    for session_id, record in records.items():
        image_rel = _normalise_rel(record.image_id)
        path = Path(image_rel)
        name = path.name
        if not name:
            raise ValueError(f"Feedback session '{session_id}' has an invalid image_id.")
        if counts[name] > 1:
            digest = hashlib.sha256(image_rel.encode("utf-8")).hexdigest()[:8]
            name = f"{path.stem}-{digest}{path.suffix}"
        result[session_id] = name
    return result


def prepare_feedback_yolo_dataset(
    dataset_path: str | Path,
    feedback_store: FeedbackStore,
    batch: FrozenFeedbackBatch,
    split_manifest: FeedbackSplitManifest,
    output_dir: str | Path,
    *,
    class_names: Sequence[str] = ("crack",),
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create a YOLO segmentation view from one frozen feedback batch."""

    root = Path(dataset_path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {root}")
    split_manifest.verify_batch(batch)
    records = _records_for_batch(feedback_store, batch)
    split_ids = set(split_manifest.train_session_ids) | set(split_manifest.validation_session_ids)
    if split_ids != set(batch.feedback_session_ids):
        raise ValueError("Feedback split membership does not exactly match the frozen batch.")
    image_ids = [record.image_id for record in records.values()]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("A frozen feedback batch may contain each image only once when materializing a segmentation dataset.")

    output = Path(output_dir).expanduser().resolve()
    if output == root:
        raise ValueError("Output directory must not be the dataset root.")
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists at '{output}'. Use --overwrite or a new path.")
        shutil.rmtree(output)
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)

    role_ids = {"train": split_manifest.train_session_ids, "validation": split_manifest.validation_session_ids}
    yolo_dirs = {"train": "train", "validation": "val"}
    destination_names = _destination_names(records)
    linkage_counts = {"hardlink": 0, "copy": 0}
    role_summaries: dict[str, Any] = {}
    outcome_counts: Counter[str] = Counter()
    mapping_rows: list[dict[str, Any]] = []

    try:
        for role, session_ids in role_ids.items():
            image_dir = temporary / "images" / yolo_dirs[role]
            label_dir = temporary / "labels" / yolo_dirs[role]
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            polygon_count = 0
            negative_count = 0
            role_outcomes: Counter[str] = Counter()

            for session_id in session_ids:
                record = records[session_id]
                image_rel = _normalise_rel(record.image_id)
                image_path = root / image_rel
                if not image_path.is_file():
                    raise FileNotFoundError(f"Feedback source image is missing: {image_path}")
                snapshot = AnnotationSnapshot.from_dict(dict(record.training_annotation))
                snapshot = _recover_blank_polygon_labels(record, snapshot, class_names)
                with Image.open(image_path) as image:
                    width, height = ImageOps.exif_transpose(image).size
                try:
                    lines = _yolo_lines(snapshot, width=int(width), height=int(height), class_names=class_names)
                except ValueError as exc:
                    raise ValueError(
                        f"Feedback session '{session_id}' for image '{image_rel}' cannot be materialized: {exc}"
                    ) from exc

                destination_name = destination_names[session_id]
                destination_image = image_dir / destination_name
                mode = _link_or_copy(image_path, destination_image)
                linkage_counts[mode] += 1
                label_path = label_dir / f"{Path(destination_name).stem}.txt"
                label_path.write_text("" if not lines else "\n".join(lines) + "\n", encoding="utf-8")

                polygon_count += len(lines)
                negative_count += int(not lines)
                role_outcomes[record.outcome.value] += 1
                outcome_counts[record.outcome.value] += 1
                mapping_rows.append(
                    {
                        "feedback_session_id": session_id,
                        "image_id": image_rel,
                        "materialized_image": destination_name,
                        "role": role,
                        "outcome": record.outcome.value,
                        "polygon_count": len(lines),
                        "negative_example": not lines,
                        "image_size": [int(width), int(height)],
                    }
                )

            role_summaries[role] = {
                "record_count": len(session_ids),
                "polygon_count": polygon_count,
                "negative_example_count": negative_count,
                "outcomes": dict(sorted(role_outcomes.items())),
            }

        names_lines = ["names:", *[f"  {index}: {name}" for index, name in enumerate(class_names)]]
        data_yaml = "\n".join([f"path: {_yaml_quote(output)}", "train: images/train", "val: images/val", *names_lines, ""])
        (temporary / "data.yaml").write_text(data_yaml, encoding="utf-8")
        report = {
            "schema_version": FEEDBACK_YOLO_DATASET_SCHEMA_VERSION,
            "batch_id": batch.batch_id,
            "model_version": batch.model_version,
            "feedback_split_digest": split_manifest.source_digest,
            "source_count": split_manifest.source_count,
            "class_names": list(class_names),
            "roles": role_summaries,
            "outcomes": dict(sorted(outcome_counts.items())),
            "linkage": linkage_counts,
            "records": sorted(mapping_rows, key=lambda item: (item["role"], item["feedback_session_id"])),
        }
        (temporary / "preparation_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(output)
        return report
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

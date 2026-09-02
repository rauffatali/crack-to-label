"""Materialize frozen MIIRAG feedback into a YOLO segmentation dataset.

The builder consumes only feedback records referenced by one immutable frozen
batch and one verified train/validation split manifest. Positive feedback uses
the final human-validated polygon geometry. A rejected model proposal is kept as
negative evidence by restoring the exact human annotation state that existed
immediately before that proposal; an actually empty state becomes an empty YOLO
label file rather than being discarded.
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

from .domain import FeedbackOutcome, FeedbackRecord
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
        x2, y2 = float(points[(index + 1) % len(points)][0]), float(
            points[(index + 1) % len(points)][1]
        )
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
        raise ValueError(
            f"Feedback polygon label '{cleaned}' is not in class_names={names}."
        ) from exc


def _training_snapshot_for_record(record: FeedbackRecord) -> AnnotationSnapshot:
    """Resolve the canonical human target represented by one feedback record.

    A rejected proposal intentionally has no ``final_annotation`` because the
    model geometry itself was discarded. Its supervised target is therefore the
    pre-proposal human state captured by the backend. This preserves unrelated
    valid cracks that existed before the false positive and produces a true empty
    negative only when that pre-proposal state was actually empty.
    """

    if record.outcome is FeedbackOutcome.REJECTED:
        raw_before = record.metadata.get("before_annotation")
        if not isinstance(raw_before, Mapping):
            raise ValueError(
                f"Rejected feedback session '{record.feedback_session_id}' is missing "
                "the pre-proposal annotation state required for negative training evidence."
            )
        return AnnotationSnapshot.from_dict(dict(raw_before))

    if record.final_annotation is None:
        raise ValueError(
            f"Feedback session '{record.feedback_session_id}' has no final annotation."
        )
    return AnnotationSnapshot.from_dict(dict(record.final_annotation))


def _yolo_lines(
    snapshot: AnnotationSnapshot,
    *,
    width: int,
    height: int,
    class_names: Sequence[str],
) -> tuple[str, ...]:
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")
    if snapshot.is_empty:
        return ()
    if snapshot.boxes and not snapshot.polygons:
        raise ValueError(
            "Segmentation feedback contains boxes without polygons and cannot be "
            "silently converted into a negative example."
        )
    if not snapshot.polygons:
        raise ValueError("Training feedback must contain polygons or be explicitly empty.")

    lines: list[str] = []
    for polygon_index, (polygon, label) in enumerate(
        zip(snapshot.polygons, snapshot.polygon_labels), start=1
    ):
        if _polygon_area(polygon) <= 0.0:
            raise ValueError(f"Feedback polygon {polygon_index} has zero area.")

        values: list[float] = []
        for point in polygon:
            x, y = float(point[0]), float(point[1])
            if x < 0 or y < 0 or x > width or y > height:
                raise ValueError(
                    f"Feedback polygon {polygon_index} contains a point outside "
                    f"the image bounds {width}x{height}: ({x}, {y})."
                )
            values.extend([x / float(width), y / float(height)])

        class_id = _class_id(label, class_names)
        payload = " ".join(f"{value:.8f}" for value in values)
        lines.append(f"{class_id} {payload}")
    return tuple(lines)


def _records_for_batch(
    feedback_store: FeedbackStore,
    batch: FrozenFeedbackBatch,
) -> dict[str, FeedbackRecord]:
    all_records = feedback_store.records(batch.model_version)
    by_session = {record.feedback_session_id: record for record in all_records}
    if len(by_session) != len(all_records):
        raise ValueError("Feedback history contains duplicate session IDs.")

    missing = [
        session_id
        for session_id in batch.feedback_session_ids
        if session_id not in by_session
    ]
    if missing:
        raise ValueError(
            "Frozen feedback batch references missing records: " + ", ".join(missing)
        )

    selected: dict[str, FeedbackRecord] = {}
    for session_id in batch.feedback_session_ids:
        record = by_session[session_id]
        if record.model_version != batch.model_version:
            raise ValueError(
                f"Feedback session '{session_id}' belongs to a different model version."
            )
        # Validate target provenance before any files are materialized. Rejected
        # feedback is valid only when its exact pre-proposal human state exists.
        _training_snapshot_for_record(record)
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

    split_ids = set(split_manifest.train_session_ids) | set(
        split_manifest.validation_session_ids
    )
    if split_ids != set(batch.feedback_session_ids):
        raise ValueError(
            "Feedback split membership does not exactly match the frozen batch."
        )

    image_ids = [record.image_id for record in records.values()]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError(
            "A frozen feedback batch may contain each image only once when "
            "materializing a segmentation dataset."
        )

    output = Path(output_dir).expanduser().resolve()
    if output == root:
        raise ValueError("Output directory must not be the dataset root.")
    if output.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists at '{output}'. Use --overwrite or a new path."
            )
        shutil.rmtree(output)

    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)

    role_ids = {
        "train": split_manifest.train_session_ids,
        "validation": split_manifest.validation_session_ids,
    }
    yolo_dirs = {"train": "train", "validation": "val"}
    destination_names = _destination_names(records)
    linkage_counts = {"hardlink": 0, "copy": 0}
    role_summaries: dict[str, Any] = {}
    outcome_counts: Counter[str] = Counter()
    mapping_rows: list[dict[str, Any]] = []
    total_negative_records = 0

    try:
        for role, session_ids in role_ids.items():
            image_dir = temporary / "images" / yolo_dirs[role]
            label_dir = temporary / "labels" / yolo_dirs[role]
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)

            polygon_count = 0
            negative_record_count = 0
            role_outcomes: Counter[str] = Counter()

            for session_id in session_ids:
                record = records[session_id]
                image_rel = _normalise_rel(record.image_id)
                image_path = root / image_rel
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Feedback source image is missing: {image_path}"
                    )

                snapshot = _training_snapshot_for_record(record)
                with Image.open(image_path) as image:
                    width, height = ImageOps.exif_transpose(image).size

                lines = _yolo_lines(
                    snapshot,
                    width=int(width),
                    height=int(height),
                    class_names=class_names,
                )

                destination_name = destination_names[session_id]
                destination_image = image_dir / destination_name
                mode = _link_or_copy(image_path, destination_image)
                linkage_counts[mode] += 1

                label_path = label_dir / f"{Path(destination_name).stem}.txt"
                label_path.write_text(
                    "" if not lines else "\n".join(lines) + "\n",
                    encoding="utf-8",
                )

                if not lines:
                    negative_record_count += 1
                    total_negative_records += 1
                polygon_count += len(lines)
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
                        "negative_target": len(lines) == 0,
                        "image_size": [int(width), int(height)],
                    }
                )

            role_summaries[role] = {
                "record_count": len(session_ids),
                "polygon_count": polygon_count,
                "negative_record_count": negative_record_count,
                "outcomes": dict(sorted(role_outcomes.items())),
            }

        names_lines = [
            "names:",
            *[f"  {index}: {name}" for index, name in enumerate(class_names)],
        ]
        data_yaml = "\n".join(
            [
                f"path: {_yaml_quote(output)}",
                "train: images/train",
                "val: images/val",
                *names_lines,
                "",
            ]
        )
        (temporary / "data.yaml").write_text(data_yaml, encoding="utf-8")

        report = {
            "schema_version": FEEDBACK_YOLO_DATASET_SCHEMA_VERSION,
            "batch_id": batch.batch_id,
            "model_version": batch.model_version,
            "feedback_split_digest": split_manifest.source_digest,
            "source_count": split_manifest.source_count,
            "negative_record_count": total_negative_records,
            "class_names": list(class_names),
            "roles": role_summaries,
            "outcomes": dict(sorted(outcome_counts.items())),
            "linkage": linkage_counts,
            "records": sorted(
                mapping_rows,
                key=lambda item: (item["role"], item["feedback_session_id"]),
            ),
        }
        (temporary / "preparation_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)
        return report
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

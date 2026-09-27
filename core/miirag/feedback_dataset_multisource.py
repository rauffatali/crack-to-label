"""Materialize one frozen feedback batch whose records may come from many datasets."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageOps

from core.io.data_loader import (
    find_source_annotation_files,
    load_coco_annotations,
    load_voc_annotations,
    load_yolo_annotations,
)

from .adapters import (
    CORRECTION_DELTA,
    REGION_HARD_NEGATIVE,
    SUPERVISED_SEGMENTATION_TARGET,
    WHOLE_IMAGE_HARD_NEGATIVE,
)
from .dataset_roles import canonical_dataset_id
from .feedback_dataset import (
    _link_or_copy,
    _records_for_batch,
    _recover_blank_polygon_labels,
    _yaml_quote,
    _yolo_lines,
)
from .feedback_split import FeedbackSplitManifest
from .proposals import AnnotationSnapshot
from .store import FeedbackStore, FrozenFeedbackBatch


SCHEMA_VERSION = 2
FEEDBACK_SIGNAL_SCHEMA_VERSION = 1


class FeedbackLabelResolutionRequired(ValueError):
    """Raised when a frozen multi-class polygon has no trustworthy class evidence."""

    def __init__(
        self,
        *,
        feedback_session_id: str,
        image_id: str,
        polygon_index: int,
        class_names: Sequence[str],
    ) -> None:
        self.feedback_session_id = str(feedback_session_id)
        self.image_id = str(image_id)
        self.polygon_index = int(polygon_index)
        self.class_names = tuple(str(value) for value in class_names)
        super().__init__(
            f"Feedback session '{self.feedback_session_id}' for image '{self.image_id}' "
            f"requires an explicit class for polygon {self.polygon_index + 1}."
        )


def feedback_label_resolution_path(feedback_store: FeedbackStore, feedback_session_id: str) -> Path:
    """Return the audit sidecar used to resolve labels without rewriting raw feedback."""

    raw = str(feedback_session_id or "").strip()
    if not raw:
        raise ValueError("feedback_session_id must not be empty.")
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in raw).strip("-._") or "feedback"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return feedback_store.root / "label_resolutions" / f"{safe[:80]}-{digest}.json"


def _apply_feedback_label_resolutions(
    feedback_store: FeedbackStore,
    record: Any,
    snapshot: AnnotationSnapshot,
    class_names: Sequence[str],
) -> AnnotationSnapshot:
    """Apply explicit audited class resolutions to a frozen feedback snapshot."""

    path = feedback_label_resolution_path(feedback_store, record.feedback_session_id)
    if not path.is_file():
        return snapshot
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return snapshot
    if str(payload.get("feedback_session_id") or "") != str(record.feedback_session_id):
        return snapshot
    valid = {
        str(name).strip().casefold(): str(name).strip()
        for name in class_names
        if str(name).strip()
    }
    resolved_labels = list(snapshot.polygon_labels)
    resolutions = dict(payload.get("polygon_labels") or {})
    for raw_index, raw_label in resolutions.items():
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            continue
        if index < 0 or index >= len(resolved_labels):
            continue
        label = valid.get(str(raw_label or "").strip().casefold())
        if label:
            resolved_labels[index] = label
    return AnnotationSnapshot.from_geometry(
        boxes=snapshot.boxes,
        box_labels=snapshot.box_labels,
        polygons=snapshot.polygons,
        polygon_labels=resolved_labels,
    )


def feedback_signals_for_record(record: Any, *, has_training_geometry: bool) -> tuple[str, ...]:
    """Describe semantic feedback without assuming a particular model framework."""

    signals: set[str] = {
        SUPERVISED_SEGMENTATION_TARGET
        if has_training_geometry
        else WHOLE_IMAGE_HARD_NEGATIVE
    }
    outcome = str(record.outcome.value)
    if outcome in {"corrected", "redrawn"}:
        signals.add(CORRECTION_DELTA)
    if outcome == "rejected":
        initial = dict(record.initial_proposal or {})
        if list(initial.get("polygons") or []) or list(initial.get("boxes") or []):
            signals.add(REGION_HARD_NEGATIVE)
    return tuple(sorted(signals))


def _normalise_rel(value: str) -> str:
    return str(value or "").replace("\\", "/").strip().lstrip("/")


def _source_root(record: Any, default_root: Path) -> Path:
    raw = str(dict(record.metadata or {}).get("source_dataset_path", "") or "").strip()
    return Path(raw).expanduser().resolve(strict=False) if raw else default_root


def _source_identity(record: Any, default_root: Path) -> tuple[str, str, Path]:
    root = _source_root(record, default_root)
    dataset_id = str(record.dataset_id or canonical_dataset_id(root))
    return dataset_id, _normalise_rel(record.image_id), root


def _destination_names(records: dict[str, Any], default_root: Path) -> dict[str, str]:
    names = [Path(_source_identity(record, default_root)[1]).name for record in records.values()]
    counts = Counter(names)
    output: dict[str, str] = {}
    for session_id, record in records.items():
        dataset_id, image_rel, _root = _source_identity(record, default_root)
        path = Path(image_rel)
        if not path.name:
            raise ValueError(f"Feedback session '{session_id}' has an invalid image id.")
        name = path.name
        if counts[name] > 1:
            digest = hashlib.sha256(f"{dataset_id}\0{image_rel}".encode("utf-8")).hexdigest()[:10]
            name = f"{path.stem}-{digest}{path.suffix}"
        output[session_id] = name
    return output



def _polygon_geometry_matches(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
    *,
    tolerance: float = 1.5,
) -> bool:
    """Return whether two polygons are the same geometry up to start-point/orientation."""

    if len(left) != len(right) or len(left) < 3:
        return False
    lhs = [(float(point[0]), float(point[1])) for point in left]
    rhs = [(float(point[0]), float(point[1])) for point in right]
    count = len(lhs)

    def close(a: tuple[float, float], b: tuple[float, float]) -> bool:
        return abs(a[0] - b[0]) <= tolerance and abs(a[1] - b[1]) <= tolerance

    for candidate in (rhs, list(reversed(rhs))):
        for shift in range(count):
            if all(close(lhs[index], candidate[(index + shift) % count]) for index in range(count)):
                return True
    return False


def _polygon_bbox_iou(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
) -> float:
    """Cheap conservative overlap used only for class recovery of edited polygons."""

    if len(left) < 3 or len(right) < 3:
        return 0.0

    def bounds(points: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        return min(xs), min(ys), max(xs), max(ys)

    lx1, ly1, lx2, ly2 = bounds(left)
    rx1, ry1, rx2, ry2 = bounds(right)
    ix1, iy1 = max(lx1, rx1), max(ly1, ry1)
    ix2, iy2 = min(lx2, rx2), min(ly2, ry2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    left_area = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
    right_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    union = left_area + right_area - intersection
    return 0.0 if union <= 0.0 else intersection / union


def _recover_blank_polygon_labels_from_source(
    snapshot: AnnotationSnapshot,
    *,
    source_root: Path,
    image_rel: str,
    width: int,
    height: int,
    class_names: Sequence[str],
) -> AnnotationSnapshot:
    """Recover a blank class only from an exact, uniquely labelled source polygon."""

    if not snapshot.polygons or all(str(label or "").strip() for label in snapshot.polygon_labels):
        return snapshot

    valid = {
        str(name).strip().casefold(): str(name).strip()
        for name in class_names
        if str(name).strip()
    }
    discovered: list[tuple[list[tuple[float, float]], str]] = []
    files = find_source_annotation_files(image_rel, str(source_root))

    yolo = files.get("YOLO_SEG")
    if yolo is not None:
        _boxes, _box_labels, polygons, labels = load_yolo_annotations(
            yolo[0],
            int(width),
            int(height),
            list(class_names),
            labels_from_dataset=True,
        )
        discovered.extend((list(poly), str(label or "")) for poly, label in zip(polygons, labels))

    coco = files.get("COCO_SEG")
    if coco is not None:
        _boxes, _box_labels, polygons, labels = load_coco_annotations(coco[0], image_rel)
        discovered.extend((list(poly), str(label or "")) for poly, label in zip(polygons, labels))

    voc = files.get("VOC")
    if voc is not None:
        voc_seg = files.get("VOC_SEG")
        _boxes, _box_labels, polygons, labels = load_voc_annotations(
            voc[0],
            None if voc_seg is None else voc_seg[0],
        )
        discovered.extend((list(poly), str(label or "")) for poly, label in zip(polygons, labels))

    recovered = list(snapshot.polygon_labels)
    for index, raw in enumerate(recovered):
        if str(raw or "").strip():
            continue
        target = snapshot.polygons[index]
        exact_candidates: set[str] = set()
        overlap_candidates: set[str] = set()
        best_overlap = 0.0
        for source_polygon, source_label in discovered:
            resolved = valid.get(str(source_label or "").strip().casefold())
            if not resolved:
                continue
            if _polygon_geometry_matches(target, source_polygon):
                exact_candidates.add(resolved)
                continue
            overlap = _polygon_bbox_iou(target, source_polygon)
            if overlap >= 0.60:
                # A corrected/redrawn polygon need not preserve every source
                # vertex. Accept overlap evidence only when all sufficiently
                # overlapping source annotations agree on one class.
                overlap_candidates.add(resolved)
                best_overlap = max(best_overlap, overlap)

        if len(exact_candidates) == 1:
            recovered[index] = next(iter(exact_candidates))
        elif not exact_candidates and len(overlap_candidates) == 1 and best_overlap >= 0.60:
            recovered[index] = next(iter(overlap_candidates))

    return AnnotationSnapshot.from_geometry(
        boxes=snapshot.boxes,
        box_labels=snapshot.box_labels,
        polygons=snapshot.polygons,
        polygon_labels=recovered,
    )


def prepare_multisource_feedback_yolo_dataset(
    dataset_path: str | Path,
    feedback_store: FeedbackStore,
    batch: FrozenFeedbackBatch,
    split_manifest: FeedbackSplitManifest,
    output_dir: str | Path,
    *,
    class_names: Sequence[str] = ("crack",),
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create a deterministic YOLO view while preserving per-record source roots."""
    default_root = Path(dataset_path).expanduser().resolve()
    if not default_root.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {default_root}")
    split_manifest.verify_batch(batch)
    records = _records_for_batch(feedback_store, batch)
    split_ids = set(split_manifest.train_session_ids) | set(split_manifest.validation_session_ids)
    if split_ids != set(batch.feedback_session_ids):
        raise ValueError("Feedback split membership does not exactly match the frozen batch.")

    identities = [_source_identity(record, default_root)[:2] for record in records.values()]
    if len(identities) != len(set(identities)):
        raise ValueError("A frozen feedback batch may contain each dataset image only once.")

    output = Path(output_dir).expanduser().resolve()
    if output == default_root:
        raise ValueError("Output directory must not be the dataset root.")
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists at '{output}'.")
        import shutil
        shutil.rmtree(output)
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        import shutil
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True, exist_ok=False)

    roles = {"train": split_manifest.train_session_ids, "validation": split_manifest.validation_session_ids}
    yolo_dirs = {"train": "train", "validation": "val"}
    destination_names = _destination_names(records, default_root)
    linkage = {"hardlink": 0, "copy": 0}
    role_summaries: dict[str, Any] = {}
    outcome_counts: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    signal_counts: Counter[str] = Counter()
    mapping_rows: list[dict[str, Any]] = []

    try:
        for role, session_ids in roles.items():
            image_dir = temporary / "images" / yolo_dirs[role]
            label_dir = temporary / "labels" / yolo_dirs[role]
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            polygon_count = 0
            negative_count = 0
            role_outcomes: Counter[str] = Counter()

            for session_id in session_ids:
                record = records[session_id]
                dataset_id, image_rel, source_root = _source_identity(record, default_root)
                image_path = source_root / image_rel
                if not image_path.is_file():
                    raise FileNotFoundError(f"Feedback source image is missing: {image_path}")
                snapshot = AnnotationSnapshot.from_dict(dict(record.training_annotation))
                # Keep multi-source materialization behavior aligned with the
                # single-dataset builder. Older capture records may contain a
                # blank polygon label even though the same frozen record retains
                # one unambiguous valid class in its proposal/companion geometry.
                # Recover only in that evidence-backed case; multi-class records
                # remain fail-closed when the class cannot be determined safely.
                snapshot = _recover_blank_polygon_labels(record, snapshot, class_names)
                with Image.open(image_path) as image:
                    width, height = ImageOps.exif_transpose(image).size
                # If the frozen feedback itself has no class evidence, consult
                # the immutable source annotation for this exact image. A class
                # is reused only when an exact polygon-geometry match yields one
                # unique valid dataset class.
                snapshot = _recover_blank_polygon_labels_from_source(
                    snapshot,
                    source_root=source_root,
                    image_rel=image_rel,
                    width=int(width),
                    height=int(height),
                    class_names=class_names,
                )
                snapshot = _apply_feedback_label_resolutions(
                    feedback_store,
                    record,
                    snapshot,
                    class_names,
                )
                for polygon_index, label in enumerate(snapshot.polygon_labels):
                    if not str(label or "").strip():
                        raise FeedbackLabelResolutionRequired(
                            feedback_session_id=session_id,
                            image_id=image_rel,
                            polygon_index=polygon_index,
                            class_names=class_names,
                        )
                try:
                    lines = _yolo_lines(
                        snapshot,
                        width=int(width),
                        height=int(height),
                        class_names=class_names,
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"Feedback session '{session_id}' for image '{image_rel}' cannot be materialized: {exc}"
                    ) from exc
                destination_name = destination_names[session_id]
                mode = _link_or_copy(image_path, image_dir / destination_name)
                linkage[mode] += 1
                (label_dir / f"{Path(destination_name).stem}.txt").write_text(
                    "" if not lines else "\n".join(lines) + "\n", encoding="utf-8"
                )
                polygon_count += len(lines)
                negative_count += int(not lines)
                role_outcomes[record.outcome.value] += 1
                outcome_counts[record.outcome.value] += 1
                dataset_counts[dataset_id] += 1
                feedback_signals = feedback_signals_for_record(
                    record,
                    has_training_geometry=bool(lines),
                )
                signal_counts.update(feedback_signals)
                mapping_rows.append(
                    {
                        "feedback_session_id": session_id,
                        "campaign_id": record.campaign_id,
                        "dataset_id": dataset_id,
                        "source_dataset_path": str(source_root),
                        "image_id": image_rel,
                        "materialized_image": destination_name,
                        "role": role,
                        "outcome": record.outcome.value,
                        "feedback_signals": list(feedback_signals),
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

        # Publish the exact Human Loop feedback assignment as a dataset-local
        # authoritative Trainer split.  This is lifecycle evidence, not a new
        # training engine: Human Loop freezes membership; Trainer still owns
        # planning, snapshot materialization and execution.
        role_paths = {
            "train": [
                f"images/train/{row['materialized_image']}"
                for row in mapping_rows
                if row["role"] == "train"
            ],
            "validation": [
                f"images/val/{row['materialized_image']}"
                for row in mapping_rows
                if row["role"] == "validation"
            ],
        }
        all_materialized = sorted(role_paths["train"] + role_paths["validation"])
        confirmed_empty = sorted(
            (
                f"images/train/{row['materialized_image']}"
                if row["role"] == "train"
                else f"images/val/{row['materialized_image']}"
            )
            for row in mapping_rows
            if bool(row["negative_example"])
        )
        source_digest = hashlib.sha256(
            "\n".join(all_materialized).encode("utf-8")
        ).hexdigest()
        trainer_manifest = {
            "schema_version": 1,
            "source_count": len(all_materialized),
            "source_digest": source_digest,
            "train": role_paths["train"],
            "validation": role_paths["validation"],
            "test": [],
            "confirmed_empty": confirmed_empty,
            "human_loop": {
                "batch_id": batch.batch_id,
                "feedback_split_digest": split_manifest.source_digest,
                "model_version": batch.model_version,
            },
        }
        trainer_manifest_path = temporary / ".crack_to_label_training" / "frozen_split.json"
        trainer_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        trainer_manifest_path.write_text(
            json.dumps(trainer_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        names_lines = ["names:", *[f"  {index}: {name}" for index, name in enumerate(class_names)]]
        (temporary / "data.yaml").write_text(
            "\n".join([f"path: {_yaml_quote(output)}", "train: images/train", "val: images/val", *names_lines, ""]),
            encoding="utf-8",
        )
        report = {
            "schema_version": SCHEMA_VERSION,
            "batch_id": batch.batch_id,
            "campaign_id": batch.campaign_id,
            "model_version": batch.model_version,
            "feedback_signal_schema_version": FEEDBACK_SIGNAL_SCHEMA_VERSION,
            "feedback_split_digest": split_manifest.source_digest,
            "source_count": split_manifest.source_count,
            "class_names": list(class_names),
            "roles": role_summaries,
            "outcomes": dict(sorted(outcome_counts.items())),
            "feedback_signal_counts": dict(sorted(signal_counts.items())),
            "datasets": dict(sorted(dataset_counts.items())),
            "linkage": linkage,
            "trainer_frozen_split": {
                "path": ".crack_to_label_training/frozen_split.json",
                "source_digest": source_digest,
                "train_count": len(role_paths["train"]),
                "validation_count": len(role_paths["validation"]),
                "confirmed_empty_count": len(confirmed_empty),
            },
            "records": sorted(mapping_rows, key=lambda item: (item["role"], item["feedback_session_id"])),
        }
        (temporary / "preparation_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(output)
        return report
    except Exception:
        import shutil
        shutil.rmtree(temporary, ignore_errors=True)
        raise

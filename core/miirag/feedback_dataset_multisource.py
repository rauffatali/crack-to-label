"""Materialize one frozen feedback batch whose records may come from many datasets."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageOps

from .dataset_roles import canonical_dataset_id
from .feedback_dataset import _link_or_copy, _records_for_batch, _yaml_quote, _yolo_lines
from .feedback_split import FeedbackSplitManifest
from .proposals import AnnotationSnapshot
from .store import FeedbackStore, FrozenFeedbackBatch


SCHEMA_VERSION = 2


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

    roles = {
        "train": split_manifest.train_session_ids,
        "validation": split_manifest.validation_session_ids,
    }
    yolo_dirs = {"train": "train", "validation": "val"}
    destination_names = _destination_names(records, default_root)
    linkage = {"hardlink": 0, "copy": 0}
    role_summaries: dict[str, Any] = {}
    outcome_counts: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    mapping_rows: list[dict[str, Any]] = []

    try:
        for role, session_ids in roles.items():
            image_dir = temporary / "images" / yolo_dirs[role]
            label_dir = temporary / "labels" / yolo_dirs[role]
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            polygon_count = 0
            role_outcomes: Counter[str] = Counter()

            for session_id in session_ids:
                record = records[session_id]
                dataset_id, image_rel, source_root = _source_identity(record, default_root)
                image_path = source_root / image_rel
                if not image_path.is_file():
                    raise FileNotFoundError(f"Feedback source image is missing: {image_path}")
                snapshot = AnnotationSnapshot.from_dict(dict(record.final_annotation or {}))
                with Image.open(image_path) as image:
                    width, height = ImageOps.exif_transpose(image).size
                lines = _yolo_lines(
                    snapshot,
                    width=int(width),
                    height=int(height),
                    class_names=class_names,
                )
                destination_name = destination_names[session_id]
                mode = _link_or_copy(image_path, image_dir / destination_name)
                linkage[mode] += 1
                (label_dir / f"{Path(destination_name).stem}.txt").write_text(
                    "\n".join(lines) + "\n", encoding="utf-8"
                )
                polygon_count += len(lines)
                role_outcomes[record.outcome.value] += 1
                outcome_counts[record.outcome.value] += 1
                dataset_counts[dataset_id] += 1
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
                        "polygon_count": len(lines),
                        "image_size": [int(width), int(height)],
                    }
                )
            role_summaries[role] = {
                "record_count": len(session_ids),
                "polygon_count": polygon_count,
                "outcomes": dict(sorted(role_outcomes.items())),
            }

        names_lines = ["names:", *[f"  {index}: {name}" for index, name in enumerate(class_names)]]
        (temporary / "data.yaml").write_text(
            "\n".join(
                [
                    f"path: {_yaml_quote(output)}",
                    "train: images/train",
                    "val: images/val",
                    *names_lines,
                    "",
                ]
            ),
            encoding="utf-8",
        )
        report = {
            "schema_version": SCHEMA_VERSION,
            "batch_id": batch.batch_id,
            "campaign_id": batch.campaign_id,
            "model_version": batch.model_version,
            "feedback_split_digest": split_manifest.source_digest,
            "source_count": split_manifest.source_count,
            "class_names": list(class_names),
            "roles": role_summaries,
            "outcomes": dict(sorted(outcome_counts.items())),
            "datasets": dict(sorted(dataset_counts.items())),
            "linkage": linkage,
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

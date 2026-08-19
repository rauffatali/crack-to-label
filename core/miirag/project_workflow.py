"""Configuration-driven dataset preparation for teammate MIIRAG experiments."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from core.trainer.frozen_split_install import (
    NATIVE_FROZEN_SPLIT_RELATIVE_PATH,
    install_profile_frozen_split,
)

from .dataset_audit import audit_dataset, write_audit_report
from .domain import HumanLoopConfig
from .mask_semantics import inspect_mask_semantics, write_mask_semantics_report
from .project_config import REPO_ROOT, human_loop_defaults, resolve_project_config
from .service import HumanLoopService
from .splits import (
    DatasetSplitConfig,
    DatasetSplitManifest,
    build_split_manifest,
    load_split_manifest,
    save_split_manifest,
)
from .yolo_dataset import prepare_yolo_segmentation_dataset


@dataclass(frozen=True)
class ProjectPreparationResult:
    dataset_path: Path
    profile_id: str
    audit_report: Path
    split_manifest: Path
    trainer_split_manifest: Path
    mask_semantics: Path
    yolo_dir: Path
    data_config: Path
    preparation_report: Path
    reused_yolo_view: bool
    train_count: int
    validation_count: int
    test_count: int
    source_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_path": str(self.dataset_path),
            "profile_id": self.profile_id,
            "audit_report": str(self.audit_report),
            "split_manifest": str(self.split_manifest),
            "trainer_split_manifest": str(self.trainer_split_manifest),
            "mask_semantics": str(self.mask_semantics),
            "yolo_dir": str(self.yolo_dir),
            "data_config": str(self.data_config),
            "preparation_report": str(self.preparation_report),
            "reused_yolo_view": self.reused_yolo_view,
            "train_count": self.train_count,
            "validation_count": self.validation_count,
            "test_count": self.test_count,
            "source_digest": self.source_digest,
        }


def _split_config(config: Mapping[str, Any]) -> DatasetSplitConfig:
    values = dict(config.get("baseline_split") or {})
    return DatasetSplitConfig(
        train_fraction=float(values.get("train_fraction", 0.70)),
        validation_fraction=float(values.get("validation_fraction", 0.15)),
        test_fraction=float(values.get("test_fraction", 0.15)),
        seed=int(values.get("seed", 42)),
    )


def _resolve_profile_manifest(profile: Mapping[str, Any]) -> Path | None:
    raw = str(profile.get("baseline_split_manifest", "") or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _select_split(
    dataset: Path,
    workspace: Path,
    profile: Mapping[str, Any],
    image_ids: list[str],
    desired: DatasetSplitConfig,
    *,
    replace_local_split: bool,
) -> tuple[DatasetSplitManifest, Path]:
    pinned = _resolve_profile_manifest(profile)
    if pinned is not None:
        manifest = load_split_manifest(pinned)
        manifest.verify_source(image_ids)
        if manifest.config != desired:
            raise ValueError(
                "This dataset profile pins an authoritative baseline split whose fractions/seed "
                "do not match the current MIIRAG settings. Restore the profile's split settings "
                "instead of regenerating the scientific split."
            )
        return manifest, pinned

    destination = workspace / "baseline_split.json"
    if destination.exists() and not replace_local_split:
        manifest = load_split_manifest(destination)
        manifest.verify_source(image_ids)
        if manifest.config != desired:
            raise ValueError(
                "A baseline split is already frozen for this dataset with different settings. "
                "Use a new dataset workspace/experiment, or rerun preparation with "
                "--replace-split only before any baseline model has been trained."
            )
        return manifest, destination

    registry = workspace / "models" / "model_registry.json"
    if replace_local_split and registry.exists():
        raise ValueError(
            "Refusing to replace the frozen baseline split because a MIIRAG model registry "
            "already exists. Start a new experiment instead of changing the split underneath results."
        )

    manifest = build_split_manifest(image_ids, desired)
    save_split_manifest(destination, manifest, overwrite=replace_local_split)
    return manifest, destination


def _load_preparation_report(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("YOLO preparation report must contain a JSON object.")
    return payload


def prepare_configured_dataset(
    config: Mapping[str, Any] | None = None,
    *,
    verify_files: bool = False,
    rebuild_yolo: bool = False,
    replace_local_split: bool = False,
) -> ProjectPreparationResult:
    """Audit, freeze/reuse a split, inspect masks, and create the YOLO baseline view.

    The frozen experiment split is also published into Trainer's dataset-local
    authority location. This is intentionally dataset-neutral: a profile may
    provide a pre-agreed split, or MIIRAG may freeze a new split for another
    dataset. Datasets trained directly in Trainer without MIIRAG preparation
    remain free to use Trainer's existing split controls.
    """

    resolved = dict(config or resolve_project_config())
    dataset_cfg = dict(resolved.get("dataset") or {})
    profile = dict(resolved.get("dataset_profile") or {})
    dataset_raw = str(dataset_cfg.get("path", "") or "").strip()
    if not dataset_raw:
        raise ValueError("Dataset path is not configured. Use the MIIRAG UI or `python -m miirag setup`.")
    dataset = Path(dataset_raw).expanduser().resolve()
    if not dataset.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset}")

    profile_id = str(profile.get("id", dataset_cfg.get("profile", "")) or "").strip()
    if str(profile.get("task", "")) != "binary-mask-segmentation":
        raise ValueError(
            f"Dataset profile '{profile_id}' is not a supported binary-mask-segmentation profile."
        )

    image_dir = dataset / str((profile.get("images") or {}).get("directory", "images"))
    mask_dir = dataset / str((profile.get("masks") or {}).get("directory", "masks"))
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Profile image directory does not exist: {image_dir}")
    if not mask_dir.is_dir():
        raise NotADirectoryError(f"Profile mask directory does not exist: {mask_dir}")

    workspace = dataset / "output" / "miirag"
    workspace.mkdir(parents=True, exist_ok=True)

    service = HumanLoopService(workspace)
    if not service.config_path.exists():
        service.save_config(HumanLoopConfig.from_dict(human_loop_defaults(resolved)))

    audit = audit_dataset(dataset, inspect_dimensions=True, verify_files=verify_files)
    if not bool((audit.get("summary") or {}).get("ready_for_split")):
        raise ValueError(
            "Dataset audit failed. Fix missing/orphan masks, duplicate stems, unreadable files "
            "or dimension mismatches before preparing a MIIRAG experiment."
        )
    audit_path = write_audit_report(audit, workspace / "dataset_audit.json")

    image_ids = [str(item["image"]) for item in audit.get("pairs", [])]
    split, split_path = _select_split(
        dataset,
        workspace,
        profile,
        image_ids,
        _split_config(resolved),
        replace_local_split=replace_local_split,
    )

    # Publish exactly the same verified scientific split to standalone Trainer.
    # The installer refuses inventory drift and conflicting existing authority.
    trainer_split = install_profile_frozen_split(
        dataset_root=dataset,
        source_manifest=split_path,
        image_ids=image_ids,
    )
    trainer_split_path = dataset / NATIVE_FROZEN_SPLIT_RELATIVE_PATH
    if trainer_split.source_digest != split.source_digest:
        raise ValueError(
            "Trainer frozen split identity does not match the prepared MIIRAG split."
        )

    semantics = inspect_mask_semantics(dataset, audit)
    semantics_path = write_mask_semantics_report(
        semantics,
        workspace / "mask_semantics.json",
    )

    yolo_dir = workspace / "v0_yolo_seg"
    preparation_report = yolo_dir / "preparation_report.json"
    data_config = yolo_dir / "data.yaml"
    reused = False

    if yolo_dir.exists() and not rebuild_yolo:
        if not preparation_report.is_file() or not data_config.is_file():
            raise ValueError(
                f"Incomplete prepared dataset exists at {yolo_dir}. Use --rebuild-yolo to recreate it."
            )
        report = _load_preparation_report(preparation_report)
        if str(report.get("source_split_digest", "")) != split.source_digest:
            raise ValueError(
                "Existing prepared YOLO data belongs to a different frozen split. "
                "Use a new experiment or --rebuild-yolo only after confirming the split is correct."
            )
        reused = True
    else:
        class_names = list(profile.get("class_names") or ["crack"])
        if len(class_names) != 1:
            raise ValueError(
                "The current binary-mask adapter supports exactly one foreground class per profile."
            )
        prepare_yolo_segmentation_dataset(
            dataset,
            split,
            semantics,
            yolo_dir,
            class_name=str(class_names[0]),
            overwrite=rebuild_yolo,
        )

    return ProjectPreparationResult(
        dataset_path=dataset,
        profile_id=profile_id,
        audit_report=audit_path,
        split_manifest=split_path,
        trainer_split_manifest=trainer_split_path,
        mask_semantics=semantics_path,
        yolo_dir=yolo_dir,
        data_config=data_config,
        preparation_report=preparation_report,
        reused_yolo_view=reused,
        train_count=len(split.train),
        validation_count=len(split.validation),
        test_count=len(split.test),
        source_digest=split.source_digest,
    )

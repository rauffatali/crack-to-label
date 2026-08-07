"""Local dataset audit utilities for the MIIRAG baseline workflow.

The real road-damage datasets are intentionally kept outside the Git repository.
This module inspects an extracted dataset in place and writes a small JSON report
that can be reviewed or shared without copying the image data itself.

The audit is conservative. A dataset is considered ready for a frozen baseline
split only when every discovered image has exactly one resolved mask, no orphan
mask images remain, image stems are unique, all inspected files are readable,
and paired image/mask dimensions agree.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image

from core.io.dataset_idx import build_index
from core.io.dataset_layout import SOURCE_MASK_DIR_NAMES
from core.io.utils import image_annotation_dir, image_mask_patterns


AUDIT_SCHEMA_VERSION = 1
_MASK_IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".pgm", ".webp"}
)


def _size_label(size: tuple[int, int]) -> str:
    """Return a stable ``WIDTHxHEIGHT`` label for report aggregation."""

    return f"{size[0]}x{size[1]}"


def _read_image_size(path: Path, *, verify: bool) -> tuple[int, int]:
    """Read image dimensions and optionally ask Pillow to verify file integrity."""

    with Image.open(path) as image:
        size = (int(image.width), int(image.height))
        if verify:
            image.verify()
        return size


def _find_mask_for_image(dataset_root: Path, image_rel: str) -> tuple[Path, str] | None:
    """Resolve one image's source mask using Crack-to-Label's source priority."""

    image_name = Path(image_rel).name
    base_name = Path(image_name).stem
    patterns = [pattern.lower() for pattern in image_mask_patterns(base_name)]

    for source_dir in SOURCE_MASK_DIR_NAMES:
        directory = Path(image_annotation_dir(str(dataset_root), image_rel, source_dir))
        if not directory.is_dir():
            continue
        try:
            available = {
                child.name.lower(): child
                for child in directory.iterdir()
                if child.is_file()
            }
        except OSError:
            continue
        for pattern in patterns:
            matched = available.get(pattern)
            if matched is not None:
                return matched, source_dir
    return None


def _all_mask_image_files(index, dataset_root: Path) -> set[str]:
    """Return all image-like files indexed under supported source-mask roots."""

    paths: set[str] = set()
    for directory_rel, names in (index.mask_files or {}).items():
        directory = dataset_root / directory_rel
        for name in names:
            if Path(name).suffix.lower() not in _MASK_IMAGE_EXTENSIONS:
                continue
            paths.add((directory / name).relative_to(dataset_root).as_posix())
    return paths


def _inventory_digest(dataset_root: Path, relative_paths: list[str]) -> str:
    """Hash sorted relative paths and file sizes without reading multi-gigabyte data.

    This digest is an inventory fingerprint rather than a cryptographic content
    checksum. It is intentionally inexpensive enough to regenerate before every
    experiment. The report records the digest basis explicitly.
    """

    hasher = hashlib.sha256()
    for relative in sorted(relative_paths):
        path = dataset_root / relative
        try:
            size = path.stat().st_size
        except OSError:
            size = -1
        hasher.update(relative.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(size).encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def audit_dataset(
    dataset_path: str | Path,
    *,
    inspect_dimensions: bool = True,
    verify_files: bool = False,
) -> dict[str, Any]:
    """Audit a Crack-to-Label image-mask dataset and return a JSON-ready report.

    Args:
        dataset_path: Extracted dataset root containing ``images`` and a supported
            source-mask directory such as ``masks`` or ``annotations``.
        inspect_dimensions: Open paired images and masks with Pillow and compare
            their dimensions. Enabled by default because segmentation masks must
            align pixel-for-pixel with source images.
        verify_files: Run Pillow's integrity verification in addition to reading
            dimensions. This is slower and therefore optional for large datasets.

    Returns:
        Dictionary containing summary counts, pair inventory, issues, dimension
        statistics and a reproducible inventory digest.

    Raises:
        FileNotFoundError: If the supplied dataset path does not exist.
        NotADirectoryError: If the supplied path is not a directory.
        ValueError: If no images are discovered by Crack-to-Label's indexer.
    """

    root = Path(dataset_path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {root}")

    index = build_index(str(root))
    images = sorted(str(path).replace("\\", "/") for path in index.images)
    if not images:
        raise ValueError("No source images were found in the dataset.")

    duplicate_stems: dict[str, list[str]] = {}
    by_stem: dict[str, list[str]] = defaultdict(list)
    for relative in images:
        by_stem[Path(relative).stem.lower()].append(relative)
    for stem, members in sorted(by_stem.items()):
        if len(members) > 1:
            duplicate_stems[stem] = sorted(members)

    pairs: list[dict[str, Any]] = []
    missing_masks: list[str] = []
    dimension_mismatches: list[dict[str, Any]] = []
    unreadable_files: list[dict[str, str]] = []
    used_masks: set[str] = set()
    image_dimensions: Counter[str] = Counter()
    mask_dimensions: Counter[str] = Counter()
    image_extensions: Counter[str] = Counter()
    mask_extensions: Counter[str] = Counter()

    for image_rel in images:
        image_extensions[Path(image_rel).suffix.lower()] += 1
        resolved = _find_mask_for_image(root, image_rel)
        if resolved is None:
            missing_masks.append(image_rel)
            continue

        mask_path, source_dir = resolved
        mask_rel = mask_path.relative_to(root).as_posix()
        used_masks.add(mask_rel)
        mask_extensions[mask_path.suffix.lower()] += 1

        pair: dict[str, Any] = {
            "image": image_rel,
            "mask": mask_rel,
            "mask_source": source_dir,
        }

        if inspect_dimensions:
            image_size: tuple[int, int] | None = None
            mask_size: tuple[int, int] | None = None
            try:
                image_size = _read_image_size(root / image_rel, verify=verify_files)
                image_dimensions[_size_label(image_size)] += 1
                pair["image_size"] = list(image_size)
            except Exception as exc:  # Pillow exposes several decoder exceptions.
                unreadable_files.append(
                    {"path": image_rel, "role": "image", "error": f"{type(exc).__name__}: {exc}"}
                )

            try:
                mask_size = _read_image_size(mask_path, verify=verify_files)
                mask_dimensions[_size_label(mask_size)] += 1
                pair["mask_size"] = list(mask_size)
            except Exception as exc:
                unreadable_files.append(
                    {"path": mask_rel, "role": "mask", "error": f"{type(exc).__name__}: {exc}"}
                )

            if image_size is not None and mask_size is not None and image_size != mask_size:
                mismatch = {
                    "image": image_rel,
                    "mask": mask_rel,
                    "image_size": list(image_size),
                    "mask_size": list(mask_size),
                }
                dimension_mismatches.append(mismatch)

        pairs.append(pair)

    all_mask_files = _all_mask_image_files(index, root)
    orphan_masks = sorted(all_mask_files - used_masks)

    inventory_paths = images + sorted(all_mask_files)
    ready_for_split = not any(
        (
            missing_masks,
            orphan_masks,
            duplicate_stems,
            dimension_mismatches,
            unreadable_files,
        )
    )

    report: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(root),
        "source_mask_priority": list(SOURCE_MASK_DIR_NAMES),
        "audit_options": {
            "inspect_dimensions": inspect_dimensions,
            "verify_files": verify_files,
        },
        "summary": {
            "image_count": len(images),
            "mask_image_count": len(all_mask_files),
            "paired_count": len(pairs),
            "missing_mask_count": len(missing_masks),
            "orphan_mask_count": len(orphan_masks),
            "duplicate_image_stem_count": len(duplicate_stems),
            "dimension_mismatch_count": len(dimension_mismatches),
            "unreadable_file_count": len(unreadable_files),
            "ready_for_split": ready_for_split,
        },
        "formats": {
            "image_extensions": dict(sorted(image_extensions.items())),
            "mask_extensions": dict(sorted(mask_extensions.items())),
        },
        "dimensions": {
            "images": dict(sorted(image_dimensions.items())),
            "masks": dict(sorted(mask_dimensions.items())),
        },
        "issues": {
            "missing_masks": sorted(missing_masks),
            "orphan_masks": orphan_masks,
            "duplicate_image_stems": duplicate_stems,
            "dimension_mismatches": dimension_mismatches,
            "unreadable_files": unreadable_files,
        },
        "pairs": pairs,
        "inventory_digest": _inventory_digest(root, inventory_paths),
        "inventory_digest_basis": "sha256(sorted(relative_path + NUL + file_size))",
    }
    return report


def write_audit_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write an audit report atomically enough for local experiment workflows."""

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    temporary.replace(destination)
    return destination

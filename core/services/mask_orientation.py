"""Deterministic EXIF-orientation decisions for raster annotation masks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.io.image import apply_exif_orientation
from core.io.image import get_exif_orientation
from core.io.utils import image_annotation_dir, image_mask_patterns
from core.storage import StorageError
from core.storage.resources import resource_directory

logger = logging.getLogger(__name__)

CACHE_SCHEMA_VERSION = 1
ORIENTATION_ALGORITHM_VERSION = "gray-alignment-v1"
SCORE_MAX_DIMENSION = 640
# Candidate scores combine normalized local contrast with edge support at the
# mask boundary.  The weights deliberately favour contrast while retaining a
# useful signal for thin, low-contrast defects.
CONTRAST_WEIGHT = 0.65
EDGE_WEIGHT = 0.35
# A candidate must lead by four normalized score points; smaller differences
# were not reliably distinguishable in low-contrast synthetic controls.
MIN_SCORE_MARGIN = 0.04
# Dataset consensus uses the same minimum median signed margin as pair scoring.
MIN_AGGREGATE_MARGIN = 0.04
# Masks outside these occupancy limits do not provide useful boundary evidence.
MIN_FOREGROUND_FRACTION = 0.0001
MAX_FOREGROUND_FRACTION = 0.95
MIN_FOREGROUND_PIXELS = 12
MIN_BOUNDARY_PIXELS = 12
# Near-flat images cannot support a meaningful intensity/gradient comparison.
MIN_IMAGE_STDDEV = 0.015
# Require at least three usable pairs and 80% directional agreement before a
# uniform convention is allowed to influence other ambiguous pairs.
AGGREGATE_MIN_EVIDENCE = 3
AGGREGATE_CONSENSUS_RATIO = 0.80
# Two confident observations on each side are required before a dataset is
# called mixed, preventing a single noisy pair from changing the convention.
MIXED_MINORITY_COUNT = 2
# Normal inference scores at most nine usable pairs selected from no more than
# 96 deterministically spread candidates in a large dataset index.
DATASET_SAMPLE_MAX = 9
DATASET_SCAN_LIMIT = 96
# Application-managed orientation decisions are reconstructable. Keep a
# generous recent set while preventing one cache file per historical dataset
# from accumulating indefinitely in long-lived installations.
MAX_ORIENTATION_CACHE_FILES = 128
# Diagnostic suppression is also process-local and reconstructable.
MAX_AMBIGUOUS_WARNING_KEYS = 256

_CACHE_LOCK = threading.RLock()
_WARNED_AMBIGUOUS: dict[tuple[str, int], None] = {}


@dataclass(frozen=True)
class MaskOrientationResolution:
    decision: str
    method: str
    confidence: float = 1.0
    score_apply: Optional[float] = None
    score_skip: Optional[float] = None

    @property
    def apply_orientation(self) -> bool:
        return self.decision == "apply"


def default_orientation_cache_dir() -> Path:
    """Return the application-managed, reconstructable orientation cache."""
    return resource_directory("mask_orientation", create=True)


def _stable_hash(value: str, length: int = 24) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()[:length]


def _dataset_id(dataset_root: Optional[str], image_path: Optional[str], mask_path: Optional[str]) -> str:
    root = os.path.normcase(os.path.realpath(str(dataset_root or "")))
    if not root:
        candidate = image_path or mask_path or "unscoped"
        root = os.path.normcase(os.path.realpath(os.path.dirname(str(candidate))))
    return _stable_hash(root)


def _pair_id(dataset_root: Optional[str], image_path: Optional[str], mask_path: Optional[str]) -> str:
    root = os.path.realpath(str(dataset_root or "")) if dataset_root else ""

    def relative(path: Optional[str]) -> str:
        if not path:
            return ""
        absolute = os.path.realpath(str(path))
        if root:
            try:
                return os.path.relpath(absolute, root).replace("\\", "/")
            except ValueError:
                pass
        return os.path.basename(absolute)

    return _stable_hash(f"{relative(image_path)}::{relative(mask_path)}")


def _fingerprint(path: Optional[str]) -> Optional[dict]:
    if not path:
        return None
    try:
        stat = os.stat(path)
        return {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    except OSError:
        return None


def _relative_path(dataset_root: Optional[str], path: Optional[str]) -> Optional[str]:
    """Return a non-absolute cache path when it stays inside the dataset root."""
    if not dataset_root or not path:
        return None
    try:
        relative = os.path.relpath(os.path.realpath(path), os.path.realpath(dataset_root))
    except ValueError:
        return None
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        return None
    return relative.replace("\\", "/")


def _record_fingerprints_valid(dataset_root: Optional[str], record: dict) -> bool:
    """Revalidate cached sample evidence without storing absolute source paths."""
    if not dataset_root:
        return False
    paths = record.get("paths")
    fingerprints = record.get("fingerprints")
    if not isinstance(paths, dict) or not isinstance(fingerprints, dict):
        return False
    root = Path(dataset_root)
    for kind in ("image", "mask"):
        relative = paths.get(kind)
        expected = fingerprints.get(kind)
        if not isinstance(relative, str) or not isinstance(expected, dict):
            return False
        candidate = (root / Path(relative)).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            return False
        if _fingerprint(str(candidate)) != expected:
            return False
    return True


def _cache_path(cache_dir: Optional[str | Path], dataset_id: str) -> Optional[Path]:
    try:
        base = Path(cache_dir) if cache_dir else default_orientation_cache_dir()
        return base / f"{dataset_id}.json"
    except (StorageError, OSError):
        # This cache is advisory. Unavailable managed storage must not
        # prevent the underlying orientation analysis.
        return None


def _empty_cache(dataset_id: str) -> dict:
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "algorithm_version": ORIENTATION_ALGORITHM_VERSION,
        "dataset_id": dataset_id,
        "dataset_fingerprint": None,
        "dataset_decision": None,
        "updated_at": None,
        "pairs": {},
    }


def _dataset_fingerprint(dataset_root: Optional[str]) -> dict:
    """Fingerprint lightweight dataset state without persisting its path."""
    if not dataset_root:
        return {}
    root = Path(dataset_root)
    result: dict[str, Optional[dict]] = {}
    for relative in (".crack_to_label_index.json", "images", "masks"):
        result[relative] = _fingerprint(str(root / relative))
    return result


def _read_cache(path: Optional[Path], dataset_id: str) -> dict:
    if path is None:
        return _empty_cache(dataset_id)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("cache root is not an object")
        if payload.get("schema_version") != CACHE_SCHEMA_VERSION:
            raise ValueError("cache schema mismatch")
        if payload.get("algorithm_version") != ORIENTATION_ALGORITHM_VERSION:
            raise ValueError("cache algorithm mismatch")
        if payload.get("dataset_id") != dataset_id or not isinstance(payload.get("pairs"), dict):
            raise ValueError("cache identity mismatch")
        payload.setdefault("dataset_fingerprint", None)
        payload.setdefault("dataset_decision", None)
        return payload
    except FileNotFoundError:
        return _empty_cache(dataset_id)
    except Exception as exc:
        logger.warning("Ignoring invalid mask-orientation cache '%s': %s", path.name, exc)
        return _empty_cache(dataset_id)


def _write_cache(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    temp_path: Optional[str] = None
    try:
        fd, temp_path = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        _prune_cache_files(path.parent, keep=path)
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def _prune_cache_files(cache_dir: Path, *, keep: Path) -> None:
    """Keep the newest bounded set of orientation cache records."""
    candidates = []
    try:
        for candidate in cache_dir.glob("*.json"):
            try:
                candidates.append((candidate.stat().st_mtime_ns, candidate.name, candidate))
            except OSError:
                continue
    except OSError:
        return
    excess = len(candidates) - MAX_ORIENTATION_CACHE_FILES
    if excess <= 0:
        return
    keep_resolved = keep.resolve()
    removable = [
        item
        for item in sorted(candidates, key=lambda item: (item[0], item[1]))
        if item[2].resolve() != keep_resolved
    ]
    for _, _, candidate in removable[:excess]:
        try:
            candidate.unlink()
        except OSError as exc:
            logger.warning(
                "Could not remove stale mask-orientation cache '%s': %s",
                candidate.name,
                exc,
            )


def _scaled_size(size: Tuple[int, int]) -> Tuple[int, int]:
    width, height = size
    scale = min(1.0, SCORE_MAX_DIMENSION / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def _alignment_score(image: Image.Image, mask: Image.Image) -> Optional[float]:
    size = _scaled_size(image.size)
    gray = np.asarray(image.convert("L").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    binary = np.asarray(mask.resize(size, Image.Resampling.NEAREST)) > 0
    fraction = float(binary.mean())
    if (
        fraction < MIN_FOREGROUND_FRACTION
        or fraction > MAX_FOREGROUND_FRACTION
        or int(binary.sum()) < MIN_FOREGROUND_PIXELS
    ):
        return None
    if float(gray.std()) < MIN_IMAGE_STDDEV:
        return None

    kernel = np.ones((3, 3), np.uint8)
    binary_u8 = binary.astype(np.uint8)
    eroded = cv2.erode(binary_u8, kernel, iterations=1) > 0
    dilated = cv2.dilate(binary_u8, kernel, iterations=2) > 0
    inner_boundary = binary & ~eroded
    outer_band = dilated & ~binary
    boundary = inner_boundary | outer_band
    if int(inner_boundary.sum()) < MIN_BOUNDARY_PIXELS or int(outer_band.sum()) < MIN_BOUNDARY_PIXELS:
        return None

    gradient = cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
    )
    local_values = gray[binary | outer_band]
    local_scale = max(float(local_values.std()), 0.03)
    local_contrast = abs(float(gray[binary].mean() - gray[outer_band].mean())) / local_scale
    local_contrast = min(local_contrast / 3.0, 1.0)

    gradient_scale = max(float(np.percentile(gradient, 90)), 1e-6)
    edge_support = min(float(gradient[boundary].mean()) / gradient_scale, 1.0)
    return CONTRAST_WEIGHT * local_contrast + EDGE_WEIGHT * edge_support


def score_orientation_candidates(
    corrected_image: Image.Image,
    mask: Image.Image,
    orientation: int,
) -> Optional[MaskOrientationResolution]:
    """Compare untransformed and EXIF-transformed masks in display coordinates."""
    skip_mask = mask.resize(corrected_image.size, Image.Resampling.NEAREST)
    apply_mask = apply_exif_orientation(mask, orientation).resize(
        corrected_image.size, Image.Resampling.NEAREST
    )
    score_skip = _alignment_score(corrected_image, skip_mask)
    score_apply = _alignment_score(corrected_image, apply_mask)
    if score_skip is None or score_apply is None:
        return None
    margin = float(score_apply - score_skip)
    if abs(margin) < MIN_SCORE_MARGIN:
        return None
    decision = "apply" if margin > 0 else "skip"
    return MaskOrientationResolution(
        decision=decision,
        method="alignment_score",
        confidence=min(1.0, abs(margin) / max(MIN_SCORE_MARGIN * 4.0, 1e-9)),
        score_apply=float(score_apply),
        score_skip=float(score_skip),
    )


def aggregate_orientation_decisions(
    resolutions: Iterable[MaskOrientationResolution],
) -> Optional[MaskOrientationResolution]:
    """Aggregate pair evidence using median margin and directional agreement."""
    strong = [r for r in resolutions if r.method in {"dimensions", "alignment_score"} and r.confidence >= 0.5]
    if len(strong) < AGGREGATE_MIN_EVIDENCE:
        return None

    margins = np.asarray([
        (r.score_apply - r.score_skip)
        if r.score_apply is not None and r.score_skip is not None
        else (1.0 if r.decision == "apply" else -1.0)
        for r in strong
    ], dtype=np.float64)
    median_margin = float(np.median(margins))
    applies = int(np.sum(margins > 0))
    skips = int(np.sum(margins < 0))
    agreement = max(applies, skips) / len(strong)
    minority = min(applies, skips)

    if minority >= MIXED_MINORITY_COUNT and agreement < AGGREGATE_CONSENSUS_RATIO:
        return MaskOrientationResolution(
            "mixed", "dataset_aggregate", agreement,
            score_apply=median_margin, score_skip=0.0,
        )
    if agreement < AGGREGATE_CONSENSUS_RATIO or abs(median_margin) < MIN_AGGREGATE_MARGIN:
        return None
    return MaskOrientationResolution(
        "apply" if median_margin > 0 else "skip",
        "dataset_aggregate",
        min(1.0, agreement * abs(median_margin) / MIN_AGGREGATE_MARGIN),
        score_apply=median_margin,
        score_skip=0.0,
    )


def _cached_aggregate(payload: dict, exclude_pair: Optional[str] = None) -> Optional[MaskOrientationResolution]:
    values = []
    for key, record in payload.get("pairs", {}).items():
        if key == exclude_pair:
            continue
        try:
            values.append(MaskOrientationResolution(**record["resolution"]))
        except Exception:
            continue
    return aggregate_orientation_decisions(values)


def _dimension_resolution(
    mask_size: Tuple[int, int],
    raw_size: Optional[Tuple[int, int]],
    target_size: Optional[Tuple[int, int]],
) -> Optional[MaskOrientationResolution]:
    if target_size and raw_size and tuple(target_size) != tuple(raw_size):
        if tuple(mask_size) == tuple(target_size):
            return MaskOrientationResolution("skip", "dimensions")
        if tuple(mask_size) == tuple(raw_size):
            return MaskOrientationResolution("apply", "dimensions")
    return None


def _bounded_dataset_images(dataset_root: str, current_image: Optional[str]) -> list[str]:
    """Return deterministic, spread-out image candidates without a full scan."""
    root = Path(dataset_root)
    images: list[str] = []
    index_path = root / ".crack_to_label_index.json"
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        images = [str(root / rel) for rel in payload.get("images", []) if isinstance(rel, str)]
    except Exception:
        for image_root in [root / "images"] + [
            root / split / "images"
            for split in ("train", "val", "valid", "validation", "test")
        ]:
            if not image_root.is_dir():
                continue
            for directory, dirnames, filenames in os.walk(image_root):
                dirnames.sort()
                for filename in sorted(filenames):
                    if Path(filename).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".pgm"}:
                        images.append(str(Path(directory) / filename))
                        if len(images) >= DATASET_SCAN_LIMIT:
                            break
                if len(images) >= DATASET_SCAN_LIMIT:
                    break
            if len(images) >= DATASET_SCAN_LIMIT:
                break

    if len(images) > 1:
        # Put a representative nine-point spread first, then add denser tiers.
        # The resolver can stop after enough usable evidence without clustering
        # the initial sample at the beginning of a large dataset index.
        ordered_indexes: list[int] = []
        seen_indexes: set[int] = set()
        for count in (DATASET_SAMPLE_MAX, 18, 36, DATASET_SCAN_LIMIT):
            for index in np.linspace(0, len(images) - 1, min(count, len(images)), dtype=int):
                value = int(index)
                if value not in seen_indexes:
                    seen_indexes.add(value)
                    ordered_indexes.append(value)
                if len(ordered_indexes) >= DATASET_SCAN_LIMIT:
                    break
            if len(ordered_indexes) >= DATASET_SCAN_LIMIT:
                break
        images = [images[index] for index in ordered_indexes]
    if current_image:
        current = os.path.realpath(current_image)
        images = [current] + [path for path in images if os.path.realpath(path) != current]
    return images[:DATASET_SCAN_LIMIT]


def _mask_for_candidate(
    dataset_root: str,
    image_path: str,
    current_image_path: Optional[str],
    current_mask_path: Optional[str],
) -> Optional[str]:
    if (
        current_image_path
        and current_mask_path
        and os.path.normcase(os.path.realpath(image_path))
        == os.path.normcase(os.path.realpath(current_image_path))
    ):
        return current_mask_path

    image = Path(image_path)
    try:
        relative_image = os.path.relpath(str(image), dataset_root)
    except Exception:
        return None
    candidate_dirs = [
        Path(image_annotation_dir(dataset_root, relative_image, "masks"))
    ]

    seen: set[str] = set()
    for directory in candidate_dirs:
        key = os.path.normcase(os.path.realpath(directory))
        if key in seen:
            continue
        seen.add(key)
        for filename in image_mask_patterns(image.stem):
            path = directory / filename
            if path.is_file():
                return str(path)
    return None


def _sample_dataset_orientation(
    dataset_root: Optional[str],
    current_image_path: Optional[str],
    current_mask_path: Optional[str],
) -> tuple[Optional[MaskOrientationResolution], dict[str, dict]]:
    """Collect a bounded sample, prioritizing ambiguous EXIF pairs."""
    if not dataset_root or not os.path.isdir(dataset_root):
        return None, {}

    ambiguous: list[tuple[str, dict, MaskOrientationResolution]] = []
    decisive: list[tuple[str, dict, MaskOrientationResolution]] = []
    for scanned_count, image_path in enumerate(
        _bounded_dataset_images(dataset_root, current_image_path), start=1
    ):
        mask_path = _mask_for_candidate(dataset_root, image_path, current_image_path, current_mask_path)
        if not mask_path:
            continue
        try:
            with Image.open(image_path) as raw_image:
                orientation = int(get_exif_orientation(raw_image) or 1)
                if orientation <= 1:
                    continue
                raw_size = tuple(raw_image.size)
                corrected = ImageOps.exif_transpose(raw_image).copy()
            with Image.open(mask_path) as opened_mask:
                mask = opened_mask.convert("L")
            dimension = _dimension_resolution(mask.size, raw_size, corrected.size)
            resolution = dimension or score_orientation_candidates(corrected, mask, orientation)
            if resolution is None:
                continue
            pair_id = _pair_id(dataset_root, image_path, mask_path)
            record = {
                "orientation": orientation,
                "raw_size": list(raw_size),
                "target_size": list(corrected.size),
                "mask_size": list(mask.size),
                "fingerprints": {"image": _fingerprint(image_path), "mask": _fingerprint(mask_path)},
                "paths": {
                    "image": _relative_path(dataset_root, image_path),
                    "mask": _relative_path(dataset_root, mask_path),
                },
                "resolution": asdict(resolution),
            }
            target = ambiguous if dimension is None else decisive
            target.append((pair_id, record, resolution))
            if len(ambiguous) >= DATASET_SAMPLE_MAX and scanned_count >= 18:
                break
            if len(ambiguous) >= DATASET_SAMPLE_MAX - 2 and len(decisive) >= 2:
                break
        except Exception:
            continue

    decisive_slots = min(2, len(decisive))
    selected = (
        ambiguous[: DATASET_SAMPLE_MAX - decisive_slots]
        + decisive[:decisive_slots]
    )
    records = {pair_id: record for pair_id, record, _ in selected}
    return aggregate_orientation_decisions([resolution for _, _, resolution in selected]), records


def _dataset_decision_record(
    aggregate: MaskOrientationResolution,
    pair_ids: Iterable[str],
) -> dict:
    pair_ids = list(pair_ids)
    convention = {
        "apply": "raw",
        "skip": "display_corrected",
        "mixed": "mixed",
    }[aggregate.decision]
    return {
        "convention": convention,
        "confidence": aggregate.confidence,
        "median_margin": aggregate.score_apply,
        "usable_pairs": len(pair_ids),
        "sample_pair_ids": pair_ids,
        "algorithm_version": ORIENTATION_ALGORITHM_VERSION,
    }


def _dataset_decision_is_valid(payload: dict, dataset_root: Optional[str]) -> bool:
    decision = payload.get("dataset_decision")
    if not isinstance(decision, dict):
        return False
    pair_ids = decision.get("sample_pair_ids")
    if not isinstance(pair_ids, list) or not pair_ids:
        return False
    pairs = payload.get("pairs", {})
    return all(
        isinstance(pair_id, str)
        and isinstance(pairs.get(pair_id), dict)
        and _record_fingerprints_valid(dataset_root, pairs[pair_id])
        for pair_id in pair_ids
    )


def _legacy_fallback_decision(
    mask_size: Tuple[int, int],
    orientation: int,
    raw_size: Optional[Tuple[int, int]],
    target_size: Optional[Tuple[int, int]],
) -> str:
    """Preserve the pre-resolver heuristic when evidence is inconclusive."""
    if target_size and tuple(mask_size) == tuple(target_size):
        return "skip"
    if raw_size and target_size and orientation in (5, 6, 7, 8):
        mask_ratio = mask_size[0] / max(mask_size[1], 1)
        raw_ratio = raw_size[0] / max(raw_size[1], 1)
        target_ratio = target_size[0] / max(target_size[1], 1)
        if abs(mask_ratio - target_ratio) < abs(mask_ratio - raw_ratio):
            return "skip"
    return "apply"


def resolve_mask_orientation(
    mask: Image.Image,
    *,
    orientation: int = 1,
    target_size: Optional[Tuple[int, int]] = None,
    raw_size: Optional[Tuple[int, int]] = None,
    corrected_image: Optional[Image.Image] = None,
    explicit_decision: Optional[str] = None,
    image_path: Optional[str] = None,
    mask_path: Optional[str] = None,
    dataset_root: Optional[str] = None,
    cache_dir: Optional[str | Path] = None,
) -> MaskOrientationResolution:
    """Resolve whether a raster mask needs the source image's EXIF transform."""
    orientation = int(orientation or 1)
    if orientation <= 1:
        return MaskOrientationResolution("skip", "orientation_fast_path")
    explicit_map = {
        "apply": "apply",
        "raw": "apply",
        "skip": "skip",
        "display_corrected": "skip",
    }
    if explicit_decision in explicit_map:
        return MaskOrientationResolution(explicit_map[str(explicit_decision)], "explicit")

    dataset_id = _dataset_id(dataset_root, image_path, mask_path)
    pair_id = _pair_id(dataset_root, image_path, mask_path)
    path = _cache_path(cache_dir, dataset_id)
    mask_size = tuple(mask.size)
    dimension_resolution = _dimension_resolution(mask_size, raw_size, target_size)
    fingerprints = {"image": _fingerprint(image_path), "mask": _fingerprint(mask_path)}
    dataset_fingerprint = _dataset_fingerprint(dataset_root)
    cached_dataset_resolution: Optional[MaskOrientationResolution] = None
    with _CACHE_LOCK:
        payload = _read_cache(path, dataset_id)
        if payload.get("dataset_fingerprint") not in (None, dataset_fingerprint):
            payload = _empty_cache(dataset_id)
        payload["dataset_fingerprint"] = dataset_fingerprint
        cached = payload.get("pairs", {}).get(pair_id)
        if (
            cached
            and cached.get("fingerprints") == fingerprints
            and cached.get("orientation") == orientation
            and cached.get("raw_size") == (list(raw_size) if raw_size else None)
            and cached.get("target_size") == (list(target_size) if target_size else None)
            and cached.get("mask_size") == list(mask.size)
        ):
            try:
                resolution = MaskOrientationResolution(**cached["resolution"])
                if resolution.decision in {"apply", "skip"} and resolution.confidence >= 0.5:
                    return MaskOrientationResolution(
                        resolution.decision,
                        "cache",
                        resolution.confidence,
                        resolution.score_apply,
                        resolution.score_skip,
                    )
            except Exception:
                pass

        dataset_decision = payload.get("dataset_decision")
        if dataset_decision is not None and not _dataset_decision_is_valid(payload, dataset_root):
            payload["dataset_decision"] = None
            dataset_decision = None
        if isinstance(dataset_decision, dict):
            convention = dataset_decision.get("convention")
            if convention in {"raw", "display_corrected"}:
                cached_decision = "apply" if convention == "raw" else "skip"
                if dimension_resolution and dimension_resolution.decision != cached_decision:
                    # Decisive pair geometry disproves the uniform convention.
                    # Retain the pair result and downgrade the dataset to mixed.
                    payload["dataset_decision"] = {
                        **dataset_decision,
                        "convention": "mixed",
                        "confidence": 1.0,
                    }
                elif dimension_resolution:
                    return MaskOrientationResolution(
                        cached_decision,
                        "dataset_cache",
                        float(dataset_decision.get("confidence", 0.0)),
                        dataset_decision.get("median_margin"),
                        0.0,
                    )
                else:
                    # An uncached ambiguous pair gets one local check so a rare
                    # mixed-convention minority cannot be silently forced to
                    # the sampled majority. Its result is cached afterward.
                    cached_dataset_resolution = MaskOrientationResolution(
                        cached_decision,
                        "dataset_cache",
                        float(dataset_decision.get("confidence", 0.0)),
                        dataset_decision.get("median_margin"),
                        0.0,
                    )

    resolution = dimension_resolution

    if resolution is None and corrected_image is None and image_path:
        try:
            with Image.open(image_path) as source:
                corrected_image = ImageOps.exif_transpose(source).copy()
        except Exception:
            corrected_image = None

    if resolution is None and cached_dataset_resolution is not None:
        pair_resolution = (
            score_orientation_candidates(corrected_image, mask, orientation)
            if corrected_image is not None
            else None
        )
        if pair_resolution is None:
            resolution = cached_dataset_resolution
        else:
            if pair_resolution.decision != cached_dataset_resolution.decision:
                dataset_decision = payload.get("dataset_decision") or {}
                payload["dataset_decision"] = {
                    **dataset_decision,
                    "convention": "mixed",
                    "confidence": pair_resolution.confidence,
                }
                method = "mixed_pair_score"
            else:
                method = "dataset_cache_validated"
            resolution = MaskOrientationResolution(
                pair_resolution.decision,
                method,
                pair_resolution.confidence,
                pair_resolution.score_apply,
                pair_resolution.score_skip,
            )

    if resolution is None:
        aggregate, sampled_records = _sample_dataset_orientation(
            dataset_root, image_path, mask_path
        )
        if sampled_records:
            payload.setdefault("pairs", {}).update(sampled_records)
        if aggregate is not None:
            payload["dataset_decision"] = _dataset_decision_record(
                aggregate, sampled_records.keys()
            )
            if aggregate.decision in {"apply", "skip"}:
                resolution = MaskOrientationResolution(
                    aggregate.decision,
                    "dataset_aggregate",
                    aggregate.confidence,
                    aggregate.score_apply,
                    aggregate.score_skip,
                )
            elif aggregate.decision == "mixed":
                sampled_current = sampled_records.get(pair_id)
                if sampled_current:
                    current_resolution = MaskOrientationResolution(
                        **sampled_current["resolution"]
                    )
                    if current_resolution.confidence >= 0.5:
                        resolution = MaskOrientationResolution(
                            current_resolution.decision,
                            "mixed_pair_score",
                            current_resolution.confidence,
                            current_resolution.score_apply,
                            current_resolution.score_skip,
                        )

    if resolution is None and corrected_image is not None:
        resolution = score_orientation_candidates(corrected_image, mask, orientation)

    if resolution is None:
        aggregate = _cached_aggregate(payload, exclude_pair=pair_id)
        if aggregate and aggregate.decision in {"apply", "skip"}:
            resolution = MaskOrientationResolution(
                aggregate.decision, "dataset_aggregate", aggregate.confidence
            )

    if resolution is None:
        fallback_decision = _legacy_fallback_decision(
            mask_size, orientation, raw_size, target_size
        )
        warning_key = (dataset_id, orientation)
        if warning_key not in _WARNED_AMBIGUOUS:
            if len(_WARNED_AMBIGUOUS) >= MAX_AMBIGUOUS_WARNING_KEYS:
                try:
                    _WARNED_AMBIGUOUS.pop(next(iter(_WARNED_AMBIGUOUS)))
                except StopIteration:
                    pass
            _WARNED_AMBIGUOUS[warning_key] = None
            logger.warning(
                "Mask orientation was ambiguous (orientation=%d, mask_size=%s, raw_size=%s, target_size=%s); "
                "using the legacy compatibility decision '%s'.",
                orientation,
                mask_size,
                raw_size,
                target_size,
                fallback_decision,
            )
        resolution = MaskOrientationResolution(
            fallback_decision,
            "low_confidence_fallback",
            0.0,
        )

    if path is not None and (image_path or mask_path):
        with _CACHE_LOCK:
            latest = _read_cache(path, dataset_id)
            if latest.get("dataset_fingerprint") not in (None, dataset_fingerprint):
                latest = _empty_cache(dataset_id)
            latest["dataset_fingerprint"] = dataset_fingerprint
            latest["dataset_decision"] = payload.get("dataset_decision")
            latest.setdefault("pairs", {}).update(payload.get("pairs", {}))
            payload = latest
            payload.setdefault("pairs", {})[pair_id] = {
                "orientation": orientation,
                "raw_size": list(raw_size) if raw_size else None,
                "target_size": list(target_size) if target_size else None,
                "mask_size": list(mask_size),
                "fingerprints": fingerprints,
                "paths": {
                    "image": _relative_path(dataset_root, image_path),
                    "mask": _relative_path(dataset_root, mask_path),
                },
                "resolution": asdict(resolution),
            }
            try:
                _write_cache(path, payload)
            except Exception as exc:
                logger.warning("Could not persist mask-orientation cache '%s': %s", path.name, exc)
    return resolution

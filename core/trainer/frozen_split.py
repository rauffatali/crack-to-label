"""Generic authoritative frozen split manifests for Trainer experiments.

A frozen experiment split is stronger than a generated train/validation split:
it preserves exact train/validation membership across later training runs and,
when present, protects an explicitly held-out test role. Dataset-local manifests
may also declare trusted confirmed-empty negatives so Trainer can retain Human
Loop hard-negative feedback without treating arbitrary empty labels as training data.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping, Sequence


FROZEN_MANIFEST_SPLIT = "respect_frozen_manifest"
FROZEN_MANIFEST_SCHEMA_VERSION = 1

# Native Trainer locations come first.  The MIIRAG path is a compatibility
# bridge for experiments whose split was frozen before standalone Trainer.
_DISCOVERY_PATHS: tuple[tuple[str, str], ...] = (
    ("trainer_native", ".crack_to_label_training/frozen_split.json"),
    ("trainer_native", "output/trainer/frozen_split.json"),
    ("miirag_legacy", "output/miirag/baseline_split.json"),
)


class FrozenSplitError(ValueError):
    """Raised when an authoritative frozen split cannot be trusted."""


@dataclass(frozen=True)
class FrozenSplitManifest:
    source_kind: str
    source_relative_path: str
    source_digest: str
    source_count: int
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    manifest_digest: str
    confirmed_empty: tuple[str, ...] = ()

    @property
    def all_image_ids(self) -> tuple[str, ...]:
        return self.train + self.validation + self.test

    @property
    def role_by_image_id(self) -> dict[str, str]:
        result: dict[str, str] = {}
        result.update((value, "train") for value in self.train)
        result.update((value, "validation") for value in self.validation)
        result.update((value, "test") for value in self.test)
        return result

    def role(self, image_id: str) -> str | None:
        return self.role_by_image_id.get(normalize_image_id(image_id))

    def provenance(self) -> dict[str, object]:
        return {
            "schema_version": FROZEN_MANIFEST_SCHEMA_VERSION,
            "source_kind": self.source_kind,
            "source_relative_path": self.source_relative_path,
            "source_digest": self.source_digest,
            "source_count": self.source_count,
            "manifest_digest": self.manifest_digest,
            "train_count": len(self.train),
            "validation_count": len(self.validation),
            "test_count": len(self.test),
            "confirmed_empty_count": len(self.confirmed_empty),
        }


def normalize_image_id(value: object) -> str:
    raw = str(value).replace("\\", "/").strip()
    while raw.startswith("./"):
        raw = raw[2:]
    if not raw:
        raise FrozenSplitError("Frozen split image IDs must not be empty.")
    path = PurePosixPath(raw)
    if path.is_absolute() or ".." in path.parts:
        raise FrozenSplitError("Frozen split image IDs must stay relative to the dataset root.")
    normalized = path.as_posix()
    if normalized in {"", "."}:
        raise FrozenSplitError("Frozen split image IDs must not be empty.")
    return normalized


def source_digest(image_ids: Iterable[str]) -> str:
    normalized = sorted(normalize_image_id(value) for value in image_ids)
    if len(normalized) != len(set(normalized)):
        raise FrozenSplitError("Loaded dataset image IDs must be unique.")
    return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def _role(
    payload: Mapping[str, object],
    name: str,
    *,
    required: bool = True,
) -> tuple[str, ...]:
    values = payload.get(name)
    if not isinstance(values, list) or (required and not values):
        qualifier = "a non-empty list" if required else "a list"
        raise FrozenSplitError(f"Frozen split role '{name}' must be {qualifier}.")
    normalized = tuple(normalize_image_id(value) for value in values)
    if len(normalized) != len(set(normalized)):
        raise FrozenSplitError(f"Frozen split role '{name}' contains duplicate image IDs.")
    return normalized


def _semantic_digest(
    *, source_digest_value: str, source_count: int,
    train: Sequence[str], validation: Sequence[str], test: Sequence[str],
    confirmed_empty: Sequence[str] = (),
) -> str:
    semantic = {
        "schema_version": FROZEN_MANIFEST_SCHEMA_VERSION,
        "source_digest": source_digest_value,
        "source_count": source_count,
        "train": sorted(train),
        "validation": sorted(validation),
        "test": sorted(test),
        "confirmed_empty": sorted(confirmed_empty),
    }
    encoded = json.dumps(
        semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def load_frozen_split_manifest(
    path: Path,
    *,
    dataset_root: Path,
    image_ids: Sequence[str],
    source_kind: str,
) -> FrozenSplitManifest:
    root = Path(dataset_root).resolve()
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise FrozenSplitError("Frozen split manifest must stay below the dataset root.") from exc
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FrozenSplitError("Frozen split manifest is not readable JSON.") from exc
    if not isinstance(payload, dict):
        raise FrozenSplitError("Frozen split manifest must be a JSON object.")

    train = _role(payload, "train")
    validation = _role(payload, "validation")
    human_loop_contract = payload.get("human_loop")
    is_human_loop_feedback = (
        isinstance(human_loop_contract, Mapping)
        and bool(str(human_loop_contract.get("batch_id") or "").strip())
    )
    # Only an explicitly identified Human Loop adaptation dataset may omit a
    # test role. Ordinary scientific frozen splits keep the protected-test
    # invariant unchanged.
    test = _role(payload, "test", required=not is_human_loop_feedback)
    train_set, validation_set, test_set = set(train), set(validation), set(test)
    if train_set & validation_set or train_set & test_set or validation_set & test_set:
        raise FrozenSplitError("Frozen train, validation, and test roles must not overlap.")

    manifest_ids = train_set | validation_set | test_set
    raw_confirmed_empty = payload.get("confirmed_empty", [])
    if not isinstance(raw_confirmed_empty, list):
        raise FrozenSplitError("Frozen split confirmed_empty must be a list.")
    confirmed_empty = tuple(normalize_image_id(value) for value in raw_confirmed_empty)
    if len(confirmed_empty) != len(set(confirmed_empty)):
        raise FrozenSplitError("Frozen split confirmed_empty contains duplicate image IDs.")
    if confirmed_empty and not is_human_loop_feedback:
        raise FrozenSplitError(
            "Confirmed-empty source examples require an explicit Human Loop feedback contract."
        )
    if not set(confirmed_empty).issubset(manifest_ids):
        raise FrozenSplitError(
            "Frozen confirmed-empty images must belong to train, validation, or test membership."
        )
    try:
        declared_count = int(payload["source_count"])
        declared_digest = str(payload["source_digest"]).strip().lower()
    except Exception as exc:
        raise FrozenSplitError("Frozen split source_count/source_digest are required.") from exc
    if declared_count != len(manifest_ids):
        raise FrozenSplitError("Frozen split source_count does not match its role membership.")
    if len(declared_digest) != 64 or any(ch not in "0123456789abcdef" for ch in declared_digest):
        raise FrozenSplitError("Frozen split source_digest must be a SHA-256 hex digest.")

    inventory = tuple(normalize_image_id(value) for value in image_ids)
    if len(inventory) != len(set(inventory)):
        raise FrozenSplitError("Loaded dataset image IDs must be unique.")
    current_digest = source_digest(inventory)
    if len(inventory) != declared_count or current_digest != declared_digest:
        raise FrozenSplitError(
            "The loaded dataset image inventory does not match the authoritative frozen split."
        )
    if set(inventory) != manifest_ids:
        # Digest + count already make this cryptographically redundant, but the
        # explicit set check gives a clearer invariant during tests/review.
        raise FrozenSplitError(
            "The loaded dataset membership does not match the authoritative frozen split."
        )

    return FrozenSplitManifest(
        source_kind=source_kind,
        source_relative_path=relative,
        source_digest=declared_digest,
        source_count=declared_count,
        train=train,
        validation=validation,
        test=test,
        confirmed_empty=confirmed_empty,
        manifest_digest=_semantic_digest(
            source_digest_value=declared_digest,
            source_count=declared_count,
            train=train,
            validation=validation,
            test=test,
            confirmed_empty=confirmed_empty,
        ),
    )


def discover_frozen_split_manifest(
    dataset_root: Path,
    image_ids: Sequence[str],
) -> FrozenSplitManifest | None:
    root = Path(dataset_root).resolve()
    discovered: list[FrozenSplitManifest] = []
    for source_kind, relative_path in _DISCOVERY_PATHS:
        candidate = (root / relative_path).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:  # pragma: no cover - constant paths are contained
            raise FrozenSplitError("Configured frozen split path escapes the dataset root.") from exc
        if candidate.is_file():
            discovered.append(
                load_frozen_split_manifest(
                    candidate,
                    dataset_root=root,
                    image_ids=image_ids,
                    source_kind=source_kind,
                )
            )
    if not discovered:
        return None
    digests = {item.manifest_digest for item in discovered}
    if len(digests) != 1:
        sources = ", ".join(item.source_relative_path for item in discovered)
        raise FrozenSplitError(
            f"Conflicting authoritative frozen split manifests were discovered: {sources}."
        )
    # Discovery order is intentional: prefer a native Trainer copy over the
    # legacy MIIRAG bridge when their semantic membership is identical.
    return discovered[0]


def frozen_candidate_membership(
    manifest: FrozenSplitManifest,
    candidates: Sequence[object],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    by_rel_path: dict[str, str] = {}
    for candidate in candidates:
        rel_path = normalize_image_id(getattr(candidate, "rel_path"))
        stable_id = str(getattr(candidate, "stable_id"))
        if rel_path in by_rel_path:
            raise FrozenSplitError("Frozen split candidates contain duplicate relative image paths.")
        by_rel_path[rel_path] = stable_id

    missing_train = sorted(set(manifest.train) - set(by_rel_path))
    missing_validation = sorted(set(manifest.validation) - set(by_rel_path))
    if missing_train or missing_validation:
        raise FrozenSplitError(
            "The authoritative frozen split requires every train and validation image to remain selected, compatible, and distinct."
        )

    train_ids = tuple(by_rel_path[path] for path in manifest.train)
    validation_ids = tuple(by_rel_path[path] for path in manifest.validation)
    if not train_ids or not validation_ids:
        raise FrozenSplitError("Frozen training and validation roles must both be non-empty.")
    if set(train_ids) & set(validation_ids):
        raise FrozenSplitError("A frozen candidate appears in both train and validation roles.")
    return train_ids, validation_ids

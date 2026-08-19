"""Install a profile-provided frozen split into a dataset-local Trainer workspace.

Trainer itself discovers authoritative split manifests only below the dataset
root.  A dataset profile may, however, ship a vetted manifest in the repository.
This bridge copies such a manifest into the dataset workspace only after the
manifest proves that it describes the exact currently loaded image inventory.

The installer is intentionally generic: callers supply the source manifest and
image IDs.  It does not import MIIRAG configuration or know any dataset name.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Sequence

from .frozen_split import (
    FrozenSplitError,
    FrozenSplitManifest,
    load_frozen_split_manifest,
)


NATIVE_FROZEN_SPLIT_RELATIVE_PATH = ".crack_to_label_training/frozen_split.json"


class FrozenSplitInstallError(ValueError):
    """Raised when a profile split cannot be installed without changing identity."""


def _source_payload(path: Path) -> dict:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise FrozenSplitInstallError("Profile frozen split is not readable JSON.") from exc
    if not isinstance(payload, dict):
        raise FrozenSplitInstallError("Profile frozen split must contain a JSON object.")
    # Only semantic fields are copied.  Historical timestamps/config comments
    # are intentionally not part of the native Trainer authority contract.
    return {
        "source_count": payload.get("source_count"),
        "source_digest": payload.get("source_digest"),
        "train": payload.get("train"),
        "validation": payload.get("validation"),
        "test": payload.get("test"),
    }


def _validate_staged(
    path: Path,
    *,
    dataset_root: Path,
    image_ids: Sequence[str],
) -> FrozenSplitManifest:
    try:
        return load_frozen_split_manifest(
            path,
            dataset_root=dataset_root,
            image_ids=image_ids,
            source_kind="trainer_native",
        )
    except FrozenSplitError as exc:
        raise FrozenSplitInstallError(str(exc)) from exc


def install_profile_frozen_split(
    *,
    dataset_root: Path,
    source_manifest: Path,
    image_ids: Sequence[str],
) -> FrozenSplitManifest:
    """Validate and atomically install a dataset-local Trainer split manifest.

    Existing matching authority is reused.  Existing conflicting authority is
    never overwritten.  The source manifest may live outside the dataset root;
    only a validated semantic copy is promoted inside the dataset workspace.
    """

    root = Path(dataset_root).resolve()
    if not root.is_dir():
        raise FrozenSplitInstallError("Dataset root does not exist or is not a directory.")
    source = Path(source_manifest).resolve()
    if not source.is_file():
        raise FrozenSplitInstallError("Profile frozen split manifest does not exist.")

    destination = (root / NATIVE_FROZEN_SPLIT_RELATIVE_PATH).resolve()
    try:
        destination.relative_to(root)
    except ValueError as exc:  # pragma: no cover - constant relative path
        raise FrozenSplitInstallError("Native frozen split path escapes the dataset root.") from exc

    payload = _source_payload(source)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Validate the profile semantics from a contained staging path.  This reuses
    # the same cryptographic inventory checks as normal Trainer discovery.
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=".frozen-split-",
        suffix=".json.tmp",
        dir=destination.parent,
        delete=False,
    ) as handle:
        staged = Path(handle.name)
        json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
        handle.flush()

    try:
        staged_manifest = _validate_staged(
            staged,
            dataset_root=root,
            image_ids=image_ids,
        )

        if destination.is_file():
            existing = _validate_staged(
                destination,
                dataset_root=root,
                image_ids=image_ids,
            )
            if existing.manifest_digest != staged_manifest.manifest_digest:
                raise FrozenSplitInstallError(
                    "A conflicting authoritative Trainer frozen split already exists; it was not overwritten."
                )
            return existing

        # Atomic promotion within the same directory/volume.  Refuse links and
        # unexpected pre-existing filesystem objects before replacement.
        if destination.exists() or destination.is_symlink():
            raise FrozenSplitInstallError(
                "Native frozen split destination exists but is not a regular file."
            )
        staged.replace(destination)
        return _validate_staged(
            destination,
            dataset_root=root,
            image_ids=image_ids,
        )
    finally:
        try:
            if staged.exists():
                staged.unlink()
        except OSError:
            pass

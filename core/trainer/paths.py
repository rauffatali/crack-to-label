"""Local Trainer storage paths; shared/network writers are unsupported.

Mapped network drives cannot be reliably identified here and remain unsupported.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import sys


class TrainerPathError(ValueError):
    code = "unsafe_path"


_RESERVED = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)", re.I)


def validate_source_components(relative: str) -> None:
    """Reject Windows aliases without rewriting portable source identity."""
    if os.name == "nt":
        for part in relative.split("/"):
            if (part.endswith((" ", ".")) or _RESERVED.match(part)
                    or any(c in part for c in '<>:"|?*\x00')
                    or any(ord(c) < 32 for c in part)):
                raise TrainerPathError("Windows source aliases are unsupported.")


def inspect_path(path: Path):
    """Inspect ancestors without resolving through links or reparse points."""
    path = Path(path)
    if not path.is_absolute():
        raise TrainerPathError("Trainer paths must be absolute local paths.")
    cursor = Path(path.anchor)
    try:
        for part in (None, *path.parts[1:]):
            if part is not None:
                cursor /= part
            try:
                info = cursor.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise TrainerPathError("Linked Trainer paths are unsupported.")
            if cursor != path and not stat.S_ISDIR(info.st_mode):
                raise TrainerPathError("Trainer ancestors must be directories.")
        try:
            return path.lstat()
        except FileNotFoundError:
            return None
    except OSError as exc:
        raise TrainerPathError("Trainer paths cannot be inspected safely.") from exc


def _validate_root_form(root: Path) -> None:
    value = str(root)
    if not root.is_absolute() or value.startswith(("\\\\", "//")) or root.anchor.startswith(("\\\\", "//")):
        raise TrainerPathError("Trainer storage requires an absolute local root.")
    for part in root.parts[1:]:
        protected_name = os.path.normcase(part) if os.name == "nt" else part
        if (part in {".", ".."} or protected_name == ".crack_to_label_training" or part.endswith((" ", "."))
                or _RESERVED.match(part) or any(c in part for c in '<>:"|?*\x00')
                or any(ord(c) < 32 for c in part)):
            raise TrainerPathError("Trainer root contains an unsupported path component.")


def _canonical_directory(path: Path) -> Path:
    """Resolve a safely inspected existing ancestor without creating a root."""
    ancestor, suffix = path, []
    info = inspect_path(ancestor)
    while info is None:
        if ancestor.parent == ancestor:
            raise TrainerPathError("Trainer paths have no available local ancestor.")
        suffix.append(ancestor.name)
        ancestor = ancestor.parent
        info = inspect_path(ancestor)
    if not stat.S_ISDIR(info.st_mode):
        raise TrainerPathError("Trainer storage requires a directory root.")
    try:
        canonical = Path(os.path.realpath(ancestor, strict=True))
    except (OSError, ValueError) as exc:
        raise TrainerPathError("Trainer paths cannot be canonicalized safely.") from exc
    _validate_root_form(canonical)
    canonical_info = inspect_path(canonical)
    if canonical_info is None or not stat.S_ISDIR(canonical_info.st_mode):
        raise TrainerPathError("Trainer paths cannot be canonicalized safely.")
    inspect_path(path)
    return canonical.joinpath(*reversed(suffix))


def validate_training_root(root, *, dataset_root=None) -> Path:
    root = Path(root)
    _validate_root_form(root)
    dataset_path = None
    if dataset_root is not None:
        dataset_path = Path(os.path.abspath(dataset_root))
        _validate_root_form(dataset_path)
    physical_root = _canonical_directory(root)
    if dataset_path is not None:
        dataset = os.path.normcase(str(_canonical_directory(dataset_path)))
        try:
            common = os.path.commonpath((dataset, os.path.normcase(str(physical_root))))
        except ValueError:
            common = None
        if common == dataset:
            raise TrainerPathError("Trainer storage cannot be inside the active dataset.")
    return root


def resolve_training_root(*, dataset_root=None) -> Path:
    configured = os.environ.get("CRACK_TO_LABEL_TRAINING_ROOT")
    if configured is not None:
        root = Path(configured)
    elif sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        if not local:
            raise TrainerPathError("The user-data directory is unavailable.")
        root = Path(local) / "crack-to-label" / "training"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support" / "crack-to-label" / "training"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "crack-to-label" / "training"
    return validate_training_root(root, dataset_root=dataset_root)


def snapshot_base(root: Path) -> Path:
    return root / "snapshots" / "v1"


def ensure_directory(path: Path) -> None:
    info = inspect_path(path)
    if info is not None:
        if not stat.S_ISDIR(info.st_mode):
            raise TrainerPathError("Trainer storage requires directories.")
        return
    ensure_directory(path.parent)
    path.mkdir()
    inspect_path(path)


def contained_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise TrainerPathError("Invalid snapshot-relative path.")
    parts = relative.split("/")
    if any(part in {"", ".", ".."} or ":" in part for part in parts):
        raise TrainerPathError("Invalid snapshot-relative path.")
    target = root.joinpath(*parts)
    inspect_path(target)
    return target

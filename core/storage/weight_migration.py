"""Explicit offline migration of legacy installation-owned model caches.

No project stores, research runs, provenance, credentials or arbitrary cache
subtrees are migrated. Existing destination content is never overwritten.
By default, verified sources are retained for rollback and older releases.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

from . import paths, StorageError
from .resources import resource_directory

_NATIVE_SUFFIXES = frozenset({".pt", ".pth", ".ts", ".safetensors", ".bin", ".onnx"})
_MANAGED_NAME = re.compile(r"[0-9a-f]{32}\.(?:pt|pth)\Z")
_CHUNK = 1 << 20


@dataclass(frozen=True)
class MigrationResult:
    copied: int
    verified: int
    removed: int
    bytes_copied: int
    conflicts: tuple[str, ...]
    skipped: tuple[str, ...]


def _file_state(path):
    info = paths.inspect_path(path)
    if info is None or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise OSError("Expected a regular, non-aliased weight file.")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _digest(path):
    before = _file_state(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != before:
            raise OSError("Weight changed before verification.")
        for chunk in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(chunk)
    if _file_state(path) != before:
        raise OSError("Weight changed during verification.")
    return before, digest.digest()


def _copy_verified(source, destination):
    """Return (copied, source_state, digest); raise on a name collision."""
    state, digest = _digest(source)
    paths.ensure_directory(destination.parent)
    paths.canonical_directory(destination.parent)
    if paths.inspect_path(destination) is not None:
        if _digest(destination)[1] != digest:
            raise FileExistsError("Conflicting destination weight.")
        return False, state, digest

    fd, name = tempfile.mkstemp(prefix=".ctl-migration-", suffix=".tmp",
                                dir=destination.parent)
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as output, source.open("rb") as original:
            info = os.fstat(original.fileno())
            if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != state:
                raise OSError("Weight changed before copying.")
            for chunk in iter(lambda: original.read(_CHUNK), b""):
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        if _file_state(source) != state or _digest(staged)[1] != digest:
            raise OSError("Source changed or copy verification failed.")
        try:
            # No-clobber publication in the same filesystem, including when
            # another migration has already published an identical file.
            os.link(staged, destination)
            copied = True
        except FileExistsError:
            copied = False
    finally:
        staged.unlink(missing_ok=True)
    if _digest(destination)[1] != digest:
        raise FileExistsError("Conflicting or unverifiable destination weight.")
    return copied, state, digest


def _regular_tree(directory, *, skipped, repo):
    """Traverse only the explicit legacy HF hub cache; never follow aliases."""
    try:
        info = paths.inspect_path(directory)
        if info is None:
            return
        if not stat.S_ISDIR(info.st_mode):
            raise OSError("Expected a directory.")
        children = sorted(directory.iterdir(), key=lambda p: p.name)
    except (OSError, StorageError):
        skipped.append(directory.relative_to(repo).as_posix())
        return
    for child in children:
        relative = child.relative_to(repo).as_posix()
        try:
            info = paths.inspect_path(child)
            if info is None:
                skipped.append(relative)
            elif stat.S_ISDIR(info.st_mode):
                if child.name == ".locks":
                    continue
                yield from _regular_tree(child, skipped=skipped, repo=repo)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                if child.suffix not in {".lock", ".incomplete", ".tmp"}:
                    yield child
            else:
                skipped.append(relative)
        except (OSError, StorageError):
            skipped.append(relative)


def _flat_files(directory, predicate, *, skipped, repo):
    try:
        info = paths.inspect_path(directory)
        if info is None:
            return
        if not stat.S_ISDIR(info.st_mode):
            raise OSError("Expected a directory.")
        children = sorted(directory.iterdir(), key=lambda p: p.name)
    except (OSError, StorageError):
        skipped.append(directory.relative_to(repo).as_posix())
        return
    for child in children:
        if predicate(child):
            yield child


def migrate(source_root: str | Path, *, remove_source: bool = False) -> MigrationResult:
    """Copy only recognized legacy weights into the selected application root.

    Run with the application stopped. The caller may opt into removal of
    individual files only after their destination bytes have been verified.
    Unrecognized paths, linked files, and conflicting names are left untouched.
    """
    repo = paths.canonical_directory(source_root)
    app_root = paths.resolve_application_root()
    paths.reject_overlap(app_root, repo)
    legacy = repo / "weights"
    managed = repo / ".crack_to_label_uploads" / "weights"
    hub = legacy / "huggingface" / "hub"
    skipped = []
    conflicts = []
    copied = verified = removed = bytes_copied = 0

    groups = (
        ("pretrained", legacy, _flat_files(legacy, lambda p: p.suffix.lower() in _NATIVE_SUFFIXES,
                                          skipped=skipped, repo=repo)),
        ("managed", managed, _flat_files(managed, lambda p: _MANAGED_NAME.fullmatch(p.name) is not None,
                                         skipped=skipped, repo=repo)),
        ("huggingface", hub, _regular_tree(hub, skipped=skipped, repo=repo)),
    )
    for kind, base, files in groups:
        target = resource_directory(kind, create=True)
        for source in files:
            relative = source.relative_to(repo).as_posix()
            destination = target / source.relative_to(base)
            try:
                is_new, state, digest = _copy_verified(source, destination)
                if is_new:
                    copied += 1
                    bytes_copied += state[2]
                else:
                    verified += 1
                if remove_source:
                    # Recheck immediately before removing this one source.
                    if _digest(source) != (state, digest) or _digest(destination)[1] != digest:
                        raise OSError("Weight changed after migration verification.")
                    source.unlink()
                    removed += 1
            except FileExistsError:
                conflicts.append(relative)
            except (OSError, StorageError):
                skipped.append(relative)
    # Do not recursively remove directories. Empty legacy leaves are optional
    # manual cleanup, and provenance/runs are never enumerated.
    return MigrationResult(copied, verified, removed, bytes_copied,
                           tuple(sorted(set(conflicts))), tuple(sorted(set(skipped))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True,
                        help="Legacy installation directory (application must be stopped).")
    parser.add_argument("--remove-source", action="store_true",
                        help="Remove only individual sources whose copies verify. Older releases still need their original cache.")
    args = parser.parse_args(argv)
    try:
        result = migrate(args.source_root, remove_source=args.remove_source)
    except (StorageError, OSError) as exc:
        print(f"Migration could not complete: {exc}", file=sys.stderr)
        return 1
    print(f"Copied: {result.copied}; already identical: {result.verified}; removed: {result.removed}; copied bytes: {result.bytes_copied}")
    for path in result.conflicts:
        print(f"Conflict (preserved): {path}")
    for path in result.skipped:
        print(f"Skipped (preserved): {path}")
    return 1 if result.conflicts or result.skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Read-only directory hints for advisory candidate scanning.

Negative lookups reuse directory listings. Every positive content read still
uses the authoritative path validator; every listed directory is rechecked
before publishing a completed scan. No hint can authorize snapshot creation.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat

from . import output_inventory as inv
from .output_identity import RawOutputValidationError, _assert_safe_path


def _changed():
    return inv.InventoryError("input_changed", "Dataset outputs changed during scanning. Refresh to continue.")


@dataclass(frozen=True)
class DirectoryHint:
    stamp: tuple | None
    names: frozenset[str]
    names_digest: str

    @property
    def witness(self):
        return self.stamp, self.names_digest


def _read_directory(root, path):
    before = _assert_safe_path(root, path)
    if before is None:
        return DirectoryHint(None, frozenset(), "")
    if not stat.S_ISDIR(before.st_mode):
        raise NotADirectoryError(path)
    with os.scandir(path) as entries:
        # Include non-regular entries: a linked file must never be treated
        # as an absent file and escape positive path validation.
        names = frozenset(os.path.normcase(entry.name) for entry in entries)
    after = _assert_safe_path(root, path)
    stamp = inv.InventoryReadContext._stat_signature(before)
    if after is None or inv.InventoryReadContext._stat_signature(after) != stamp:
        raise _changed()
    digest = hashlib.sha256(json.dumps(sorted(names), ensure_ascii=False,
                                      separators=(",", ":")).encode("utf-8")).hexdigest()
    return DirectoryHint(stamp, names, digest)


def verify_directories(root, directories, check_cancel):
    for path, expected in directories.items():
        check_cancel()
        try:
            actual = _read_directory(root, Path(path)).witness
        except (OSError, RawOutputValidationError) as exc:
            raise _changed() from exc
        if actual != expected:
            raise _changed()


def verify_batch_witnesses(root, directories, files, check_cancel):
    """Check that independent batch observations still agree at completion.

    Batches already re-read their actual content digests. This final advisory
    guard detects cross-batch filesystem changes, including shared documents.
    Timestamp-preserving changes still require fresh authoritative validation
    of selected members, exactly as with the incremental identity index.
    """
    parents = {}
    for value, (expected, _digest) in files.items():
        check_cancel()
        path = Path(value)
        parent = path.parent
        try:
            if parent not in parents:
                info = _assert_safe_path(root, parent)
                if info is None or not stat.S_ISDIR(info.st_mode):
                    raise _changed()
                parents[parent] = inv.InventoryReadContext._stat_signature(info)
            actual = inv.InventoryReadContext._regular_file_signature(path, path.lstat())
        except (OSError, RawOutputValidationError) as exc:
            raise _changed() from exc
        if actual != expected:
            raise _changed()
    for parent, expected in parents.items():
        check_cancel()
        try:
            info = _assert_safe_path(root, parent)
        except (OSError, RawOutputValidationError) as exc:
            raise _changed() from exc
        if info is None or inv.InventoryReadContext._stat_signature(info) != expected:
            raise _changed()
    # Detect a newly created annotation directory even when it appeared
    # during the file-signature pass and had no existing file witnesses.
    verify_directories(root, directories, check_cancel)


class CandidateReadContext(inv.InventoryReadContext):
    def __init__(self, dataset_root, *, defer_directory_verification=False):
        super().__init__(dataset_root)
        self._directory_hints = {}
        self._member_roots = {}
        self._observed_files = {}
        self.defer_directory_verification = defer_directory_verification

    def _directory_hint(self, path):
        target = Path(os.path.abspath(path))
        key = self._key(target)
        if key not in self._directory_hints:
            try:
                self._directory_hints[key] = _read_directory(self.dataset_root, target)
            except (OSError, RawOutputValidationError):
                # Unknown/unsafe directories use the original checked path,
                # not an optimistic negative answer.
                return None
        return self._directory_hints[key]

    def _may_exist(self, path):
        target = Path(os.path.abspath(path))
        hint = self._directory_hint(target.parent)
        return hint is None or os.path.normcase(target.name) in hint.names

    def existing_file(self, path):
        return self._may_exist(path) and super().existing_file(path)

    def _safe_signature(self, path):
        if not self._may_exist(path):
            raise FileNotFoundError(path)
        signature = super()._safe_signature(path)
        self._observed_files[self._key(path)] = signature
        return signature

    def assert_safe_directory(self, path):
        self._directory_hint(path)
        super().assert_safe_directory(path)

    def output_roots(self, rel_path):
        if rel_path not in self._member_roots:
            self._member_roots[rel_path] = super().output_roots(rel_path)
        return self._member_roots[rel_path]

    def has_possible_output(self, rel_path):
        for root in self.output_roots(rel_path):
            hint = self._directory_hint(root)
            if hint is None or hint.stamp is not None:
                return True
        return False

    def directory_witnesses(self):
        return {key: value.witness for key, value in self._directory_hints.items()}

    def file_witnesses(self):
        result = {key: (signature, None) for key, signature in self._observed_files.items()}
        result.update({key: (value.signature, value.digest) for key, value in self._file_bytes.items()})
        return result

    def verify_cached_inputs(self, *, check_cancel=None):
        super().verify_cached_inputs(check_cancel=check_cancel)
        if not self.defer_directory_verification:
            verify_directories(self.dataset_root, self.directory_witnesses(), check_cancel or (lambda: None))

    @staticmethod
    def _shared(path):
        value = Path(path)
        return value.suffix.lower() == ".json" and not (
            value.parent.name.lower() == "content" and value.parent.parent.name.lower() == "trainer")

    def next_batch(self):
        """Keep shared COCO, metadata and approval indexes only within a scan."""
        for mapping in (self._file_bytes, self._missing_inputs, self._json_documents, self._json_errors):
            for key in tuple(mapping):
                if not self._shared(key):
                    del mapping[key]
        for mapping in (self._annotation_parses, self._annotation_errors):
            for key in tuple(mapping):
                if not self._shared(key[0]):
                    del mapping[key]
        self.output_candidates.clear()
        self._member_roots.clear()
        self._observed_files.clear()

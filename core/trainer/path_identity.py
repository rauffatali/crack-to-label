"""Trusted Windows path identity and containment helpers.

The local training worker receives paths from two independently constructed
components: the supervisor uses a short Windows path in some environments,
while Ultralytics reports the long path returned by the framework.  String
comparison (and ``Path.resolve`` alone) is not a sufficient security boundary
for that case.  This module provides one canonical identity operation for
existing paths and conservative handling for not-yet-created children.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import ntpath
import os
from pathlib import Path
import stat
from typing import Any


class PathIdentityError(RuntimeError):
    """The trusted identity of a path could not be established."""


class PathContainmentError(PathIdentityError):
    """A framework path is not inside the approved attempt-owned root."""

    def __init__(self, message: str, *, context: dict[str, Any]) -> None:
        super().__init__(message)
        self.context = dict(context)


@dataclass(frozen=True)
class PathContainmentResult:
    root: Path
    candidate: Path
    root_identity: str
    candidate_identity: str
    contained: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "candidate": str(self.candidate),
            "root_identity": self.root_identity,
            "candidate_identity": self.candidate_identity,
            "contained": self.contained,
            "reason": self.reason,
        }


def _strip_extended_prefix(value: str) -> str:
    text = str(value)
    if os.name != "nt":
        return text
    text = text.replace("/", "\\")
    upper = text.upper()
    if upper.startswith("\\\\?\\UNC\\"):
        return r"\\" + text[8:]
    if upper.startswith("\\\\?\\") or upper.startswith("\\\\.\\"):
        return text[4:]
    return text


def _normal_form(value: str) -> str:
    text = _strip_extended_prefix(value)
    if os.name == "nt":
        # normpath preserves UNC roots and removes redundant separators/dots.
        return ntpath.normcase(ntpath.normpath(text))
    return os.path.normcase(os.path.normpath(text))


def _is_reparse(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    attributes = int(getattr(info, "st_file_attributes", 0))
    return bool(attributes & int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)))


def _assert_no_reparse_chain(path: Path) -> None:
    current = path
    while True:
        if current.exists() and _is_reparse(current):
            raise PathIdentityError("A path identity crosses a reparse point.")
        if current.parent == current:
            return
        current = current.parent


def _final_path_by_handle(path: Path) -> str | None:
    """Return the Win32 final path for an existing path when available."""
    if os.name != "nt":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    create_file.restype = ctypes.c_void_p
    handle = create_file(
        str(path),
        0x80,  # FILE_READ_ATTRIBUTES
        0x1 | 0x2 | 0x4,  # share read/write/delete
        None,
        3,  # OPEN_EXISTING
        0x02000000 if path.is_dir() else 0,
        None,
    )
    invalid = ctypes.c_void_p(-1).value
    if handle in {None, invalid}:
        return None
    try:
        get_final = kernel32.GetFinalPathNameByHandleW
        get_final.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32]
        get_final.restype = ctypes.c_uint32
        size = 512
        while size <= 32768:
            buffer = ctypes.create_unicode_buffer(size)
            result = get_final(handle, buffer, size, 0)
            if result == 0:
                return None
            if result < size:
                return buffer.value
            size *= 2
        raise PathIdentityError("The Windows final path exceeded the bounded identity buffer.")
    finally:
        kernel32.CloseHandle(handle)


def _long_path_name(path: Path) -> str | None:
    if os.name != "nt":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_long = kernel32.GetLongPathNameW
    get_long.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    get_long.restype = ctypes.c_uint32
    size = 512
    while size <= 32768:
        buffer = ctypes.create_unicode_buffer(size)
        result = get_long(str(path), buffer, size)
        if result == 0:
            return None
        if result < size:
            return buffer.value
        size *= 2
    raise PathIdentityError("The Windows long path exceeded the bounded identity buffer.")


def _nearest_existing(path: Path) -> tuple[Path, tuple[str, ...]]:
    current = path
    remainder: list[str] = []
    while True:
        try:
            exists = current.exists()
        except OSError as exc:
            raise PathIdentityError("The existing ancestor could not be inspected safely.") from exc
        if exists:
            break
        if current.parent == current:
            raise PathIdentityError("No existing ancestor is available for path identity.")
        remainder.insert(0, current.name)
        current = current.parent
    return current, tuple(remainder)


def _validate_child_components(remainder: tuple[str, ...]) -> None:
    for component in remainder:
        if component in {"", ".", ".."} or Path(component).is_absolute():
            raise PathIdentityError("A not-yet-created child contains an unsafe component.")
        if ntpath.splitdrive(component)[0] or "/" in component or "\\" in component:
            raise PathIdentityError("A not-yet-created child contains an absolute or alternate root.")


def canonicalize_path(path: str | os.PathLike[str], *, must_exist: bool = False) -> Path:
    """Resolve one path to a trusted, comparable identity.

    Existing paths use the Windows final path obtained through an opened
    handle, which expands 8.3 aliases and follows the actual filesystem object.
    For a new child only the nearest existing ancestor is canonicalized; the
    remaining components are validated and appended without resolving them.
    """
    original = Path(path)
    raw_text = _strip_extended_prefix(str(original))
    raw_parts = Path(raw_text).parts
    if ".." in raw_parts:
        raise PathIdentityError("Path traversal components are not accepted for identity checks.")
    candidate = Path(raw_text).absolute()
    try:
        exists = candidate.exists()
    except OSError as exc:
        raise PathIdentityError("The path identity could not be inspected safely.") from exc
    if os.name != "nt":
        # On POSIX systems (including macOS), standard system paths can cross
        # symlinks such as /var -> /private/var. Resolve the filesystem identity
        # first, then rely on canonical containment to reject escapes.
        if exists:
            return Path(os.path.realpath(str(candidate)))
        if must_exist:
            raise PathIdentityError("The path does not exist.")
        ancestor, remainder = _nearest_existing(candidate)
        _validate_child_components(remainder)
        ancestor_identity = Path(os.path.realpath(str(ancestor)))
        return ancestor_identity.joinpath(*remainder)

    if exists:
        _assert_no_reparse_chain(candidate)
        final = _final_path_by_handle(candidate)
        if final is None:
            final = _long_path_name(candidate)
        if final is None:
            final = os.path.realpath(str(candidate))
        return Path(_strip_extended_prefix(final))
    if must_exist:
        raise PathIdentityError("The path does not exist.")
    ancestor, remainder = _nearest_existing(candidate)
    _assert_no_reparse_chain(ancestor)
    _validate_child_components(remainder)
    ancestor_identity = canonicalize_path(ancestor, must_exist=True)
    return ancestor_identity.joinpath(*remainder)


def canonical_containment(
    root: str | os.PathLike[str],
    candidate: str | os.PathLike[str],
    *,
    candidate_must_exist: bool = False,
) -> PathContainmentResult:
    """Return a containment decision using canonical filesystem identities."""
    root_path = Path(root)
    candidate_path = Path(candidate)
    try:
        root_identity = canonicalize_path(root_path, must_exist=True)
        candidate_identity = canonicalize_path(candidate_path, must_exist=candidate_must_exist)
        root_text = _normal_form(str(root_identity))
        candidate_text = _normal_form(str(candidate_identity))
        try:
            commonpath = ntpath.commonpath if os.name == "nt" else os.path.commonpath
            contained = commonpath([root_text, candidate_text]) == root_text
        except ValueError:
            contained = False
        reason = None if contained else "candidate_outside_approved_root"
        return PathContainmentResult(
            root=root_path,
            candidate=candidate_path,
            root_identity=root_text,
            candidate_identity=candidate_text,
            contained=contained,
            reason=reason,
        )
    except PathIdentityError as exc:
        return PathContainmentResult(
            root=root_path,
            candidate=candidate_path,
            root_identity="",
            candidate_identity="",
            contained=False,
            reason=str(exc),
        )


def assert_canonical_containment(
    root: str | os.PathLike[str],
    candidate: str | os.PathLike[str],
    *,
    candidate_must_exist: bool = False,
) -> PathContainmentResult:
    result = canonical_containment(root, candidate, candidate_must_exist=candidate_must_exist)
    if not result.contained:
        raise PathContainmentError(
            "The framework-selected output directory is outside the approved training root.",
            context={
                **result.to_dict(),
                "original_root": str(root),
                "original_candidate": str(candidate),
            },
        )
    return result


def normalize_path_identity(value: str | os.PathLike[str]) -> str:
    """Normalize a textual identity for bounded private comparisons/tests."""
    return _normal_form(str(value))

"""Strict local path and application-wide project identity primitives."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import sys


_MESSAGES = {
    "invalid_storage_value": "The storage value is invalid.",
    "unsupported_storage_schema": "The storage schema is unsupported.",
    "storage_unavailable": "Storage is unavailable or incomplete.",
    "unsafe_path": "The storage path is unsafe or unsupported.",
    "application_binding_mismatch": "Application storage ownership does not match.",
    "project_not_found": "Project storage was not found.",
    "project_scope_mismatch": "Project storage provenance does not match.",
    "conflicting_root_selectors": "Application root selectors conflict.",
    "storage_busy": "Storage initialization is busy.",
    "legacy_training_root_conflict": "Legacy Trainer root conflicts with managed project storage.",
}
_RESERVED = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\.|$)", re.I)
_SCOPE = re.compile(r"[0-9a-f]{64}\Z")
PROJECT_SCOPE_DOMAIN = b"crack_to_label_project_scope_v1\0"


class StorageError(ValueError):
    def __init__(self, code):
        if type(code) is not str or code not in _MESSAGES:
            raise ValueError("Unknown storage error code.")
        self.code = code
        super().__init__(_MESSAGES[code])


def fail(code):
    raise StorageError(code) from None


def platform_name():
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "linux":
        return "linux"
    if sys.platform == "darwin":
        return "macos"
    fail("unsafe_path")


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def _text(value):
    if type(value) is str:
        return value
    if type(value) is type(Path()):
        return str(value)
    fail("invalid_storage_value")


def _path_form(text, platform):
    if type(text) is not str or type(platform) is not str or platform not in ("windows", "linux", "macos"):
        fail("invalid_storage_value")
    try:
        if not text or len(text.encode("utf-8")) > 4096:
            fail("unsafe_path")
    except UnicodeError:
        fail("unsafe_path")
    if text.startswith(("//", "\\\\")) or "\x00" in text:
        fail("unsafe_path")
    portable = text.replace("\\", "/") if platform == "windows" else text
    pure = PureWindowsPath(text) if platform == "windows" else PurePosixPath(text)
    if not pure.is_absolute() or (platform == "windows" and not re.fullmatch(r"[A-Za-z]:", pure.drive)):
        fail("unsafe_path")
    parts = portable.split("/")[1:]
    for part in parts:
        if (part in (".", "..") or part.lower() == ".crack_to_label_training"
                or part.endswith((" ", ".")) or _RESERVED.match(part)
                or any(c in part for c in '<>:"|?*\\') or any(ord(c) < 32 for c in part)):
            fail("unsafe_path")


def canonical_path_text(text, platform):
    """Normalize already physically resolved text without consulting its source."""
    _path_form(text, platform)
    if platform == "windows":
        value = str(PureWindowsPath(text)).replace("\\", "/")
        return value[0].upper() + value[1:]
    return str(PurePosixPath(text))


def inspect_path(path):
    """Reject linked ancestors before inspecting the final object."""
    _path_form(str(path), platform_name())
    try:
        # pathlib's parsed parents retain the same root-to-leaf checks
        # without repeatedly constructing and comparing growing paths.
        for cursor in (*reversed(path.parents), path):
            try:
                info = cursor.lstat()
            except FileNotFoundError:
                return None
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                fail("unsafe_path")
            if cursor is not path and not stat.S_ISDIR(info.st_mode):
                fail("unsafe_path")
        return info
    except OSError:
        fail("unsafe_path")


def canonical_directory(value, *, must_exist=True):
    text = _text(value)
    _path_form(text, platform_name())
    path = Path(text)
    info = inspect_path(path)
    if info is None and must_exist:
        fail("storage_unavailable")
    if info is not None and not stat.S_ISDIR(info.st_mode):
        fail("unsafe_path")
    ancestor, suffix = path, []
    while info is None:
        suffix.append(ancestor.name)
        ancestor = ancestor.parent
        info = inspect_path(ancestor)
    try:
        canonical = Path(os.path.realpath(ancestor, strict=True)).joinpath(*reversed(suffix))
    except (OSError, ValueError):
        fail("unsafe_path")
    result = Path(canonical_path_text(str(canonical), platform_name()))
    final = inspect_path(result)
    if final is not None:
        if not stat.S_ISDIR(final.st_mode):
            fail("unsafe_path")
        directory_identity(result)
    return result


def directory_identity(path):
    info = inspect_path(path)
    if (info is None or not stat.S_ISDIR(info.st_mode)
            or not 0 <= info.st_dev < 2 ** 128 or not 0 < info.st_ino < 2 ** 128):
        fail("unsafe_path")
    return {"platform": platform_name(), "device": str(info.st_dev), "inode": str(info.st_ino)}


def ensure_directory(path):
    info = inspect_path(path)
    if info is not None:
        if not stat.S_ISDIR(info.st_mode):
            fail("unsafe_path")
        return
    ensure_directory(path.parent)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    except OSError:
        fail("storage_unavailable")
    directory_identity(path)


def reject_overlap(application_root, project_root):
    app = os.path.normcase(str(application_root))
    project = os.path.normcase(str(project_root))
    try:
        common = os.path.commonpath((app, project))
    except ValueError:
        return
    if common in (app, project):
        fail("unsafe_path")
    # APFS may be case-insensitive without POSIX normcase reflecting that.
    # Compare existing physical ancestors as well as path spelling.
    if platform_name() == "macos":
        for owner, other in ((application_root, project_root), (project_root, application_root)):
            info = inspect_path(owner)
            if info is None:
                continue
            identity = (info.st_dev, info.st_ino)
            for ancestor in (other, *other.parents):
                actual = inspect_path(ancestor)
                if actual is not None and (actual.st_dev, actual.st_ino) == identity:
                    fail("unsafe_path")


def validate_scope_id(scope_id):
    if type(scope_id) is not str or not _SCOPE.fullmatch(scope_id):
        fail("invalid_storage_value")


def project_scope_id(project_root, platform):
    canonical = canonical_path_text(project_root, platform)
    if canonical != project_root:
        fail("invalid_storage_value")
    return hashlib.sha256(PROJECT_SCOPE_DOMAIN + canonical_json(
        {"platform": platform, "project_root": canonical})).hexdigest()


def resolve_application_root(*, root_override=None):
    configured = os.environ.get("CRACK_TO_LABEL_APP_ROOT")
    explicit = canonical_directory(root_override, must_exist=False) if root_override is not None else None
    selected = canonical_directory(configured, must_exist=False) if configured is not None else None
    if explicit is not None and selected is not None and explicit != selected:
        fail("conflicting_root_selectors")
    if explicit is not None:
        return explicit
    if selected is not None:
        return selected
    try:
        home = Path.home()
        if type(home) is not type(Path()):
            fail("storage_unavailable")
    except (RuntimeError, OSError):
        fail("storage_unavailable")
    home = canonical_directory(home)
    return canonical_directory(home / ".crack-to-label", must_exist=False)

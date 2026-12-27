"""Bounded immutable markers and process-scoped initialization coordination."""

from contextlib import contextmanager
import errno
import json
import logging
import os
import re
import stat
import time

from .paths import (canonical_json, canonical_path_text, directory_identity, fail,
                    inspect_path, platform_name, project_scope_id)


_LOG = logging.getLogger(__name__)


APPLICATION_MARKER_LIMIT = 16_384
PROJECT_MARKER_LIMIT = 8_192
_UUID = re.compile(r"[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}\Z")
_DECIMAL = re.compile(r"(?:0|[1-9][0-9]{0,38})\Z")
_APP_FIELDS = {"schema_version", "application_id", "platform", "root_path", "directory_identity"}
_PROJECT_FIELDS = {"schema_version", "application_id", "scope_id", "platform", "project_root"}


def _fields(value, names):
    if type(value) is not dict or any(type(k) is not str for k in value):
        fail("invalid_storage_value")
    schema = value.get("schema_version")
    if type(schema) is not int or not 0 <= schema <= 2 ** 63 - 1:
        fail("invalid_storage_value")
    if schema != 1:
        fail("unsupported_storage_schema")
    if set(value) != names:
        fail("invalid_storage_value")


def validate_uuid(value):
    if type(value) is not str or not _UUID.fullmatch(value):
        fail("invalid_storage_value")


def validate_identity(value):
    if type(value) is not dict or any(type(k) is not str for k in value) or set(value) != {"platform", "device", "inode"}:
        fail("invalid_storage_value")
    if type(value["platform"]) is not str or value["platform"] not in ("windows", "linux", "macos"):
        fail("invalid_storage_value")
    for name in ("device", "inode"):
        item = value[name]
        if type(item) is not str or not _DECIMAL.fullmatch(item) or int(item) >= 2 ** 128:
            fail("invalid_storage_value")
    if value["inode"] == "0":
        fail("invalid_storage_value")


def validate_marker(value, kind):
    _fields(value, _APP_FIELDS if kind == "application" else _PROJECT_FIELDS)
    validate_uuid(value["application_id"])
    platform = value["platform"]
    if type(platform) is not str or platform not in ("windows", "linux", "macos"):
        fail("invalid_storage_value")
    key = "root_path" if kind == "application" else "project_root"
    if type(value[key]) is not str:
        fail("invalid_storage_value")
    if canonical_path_text(value[key], platform) != value[key]:
        fail("invalid_storage_value")
    if kind == "application":
        validate_identity(value["directory_identity"])
        if value["directory_identity"]["platform"] != platform:
            fail("invalid_storage_value")
    else:
        from .paths import validate_scope_id
        validate_scope_id(value["scope_id"])
        if project_scope_id(value[key], platform) != value["scope_id"]:
            fail("project_scope_mismatch")


def decode_marker(encoded, kind):
    limit = APPLICATION_MARKER_LIMIT if kind == "application" else PROJECT_MARKER_LIMIT
    if type(encoded) is not bytes or len(encoded) > limit:
        fail("invalid_storage_value")

    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                fail("invalid_storage_value")
            result[key] = item
        return result

    def number(token):
        if len(token.lstrip("-")) > 39:
            fail("invalid_storage_value")
        return int(token)

    def reject(_):
        fail("invalid_storage_value")

    try:
        text = encoded.decode("utf-8")
        depth = 0
        quoted = escaped = False
        for char in text:
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "[{":
                depth += 1
                if depth > 4:
                    fail("invalid_storage_value")
            elif char in "]}":
                depth -= 1
        value = json.loads(text, object_pairs_hook=pairs, parse_int=number,
                           parse_float=reject, parse_constant=reject)
        validate_marker(value, kind)
        if canonical_json(value) != encoded:
            fail("invalid_storage_value")
        return value
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        fail("invalid_storage_value")


def _file_state(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns


def read_marker(path, kind):
    info = inspect_path(path)
    if info is None:
        fail("storage_unavailable")
    limit = APPLICATION_MARKER_LIMIT if kind == "application" else PROJECT_MARKER_LIMIT
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        fail("unsafe_path")
    if info.st_size > limit:
        fail("invalid_storage_value")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0)
                     | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if _file_state(os.fstat(stream.fileno())) != _file_state(info):
                fail("unsafe_path")
            encoded = stream.read(limit + 1)
            if _file_state(os.fstat(stream.fileno())) != _file_state(info):
                fail("unsafe_path")
        after = inspect_path(path)
        if after is None or _file_state(after) != _file_state(info):
            fail("unsafe_path")
    except OSError:
        fail("storage_unavailable")
    return decode_marker(encoded, kind)


def sync_directory(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish_marker(path, value, kind):
    validate_marker(value, kind)
    encoded = canonical_json(value)
    decode_marker(encoded, kind)
    temporary = path.with_name("." + path.name + ".pending")
    if inspect_path(path) is not None or inspect_path(temporary) is not None:
        fail("storage_unavailable")
    owner = directory_identity(path.parent)
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if directory_identity(path.parent) != owner or inspect_path(path) is not None:
            fail("unsafe_path")
        os.replace(temporary, path)
        sync_directory(path.parent)
    except OSError:
        fail("storage_unavailable")


@contextmanager
def initialization_lock(root, *, create=False, passive=False):
    """Never unlink a coordination file: waiters must share the same inode."""
    path = root / ".storage.lock"
    before = inspect_path(path)
    if passive:
        if create:
            fail("invalid_storage_value")
        if before is None:
            fail("storage_unavailable")
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            fail("unsafe_path")
        if before.st_size != 1:
            fail("storage_unavailable")
    if before is None and not create:
        fail("storage_unavailable")
    flags = os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    if create:
        flags |= os.O_CREAT
    try:
        fd = os.open(path, flags, 0o600)
    except OSError:
        _LOG.exception("Storage lock open failed")
        fail("storage_unavailable")
    acquired = False
    try:
        info = os.fstat(fd)
        current = inspect_path(path)
        if (current is None or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino)):
            fail("unsafe_path")
        if info.st_size not in (0, 1):
            fail("application_binding_mismatch")
        if passive and (_file_state(info) != _file_state(before)
                        or _file_state(current) != _file_state(before)):
            fail("unsafe_path")
        deadline = time.monotonic() + 5.0
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    _LOG.exception("Storage lock acquisition failed")
                    fail("storage_unavailable")
                if time.monotonic() >= deadline:
                    fail("storage_busy")
                time.sleep(0.01)
        # A waiter must not enter using a detached/replaced lock inode.
        current = inspect_path(path)
        locked = os.fstat(fd)
        if (current is None or not stat.S_ISREG(locked.st_mode) or locked.st_nlink != 1
                or _file_state(current) != _file_state(locked)):
            fail("unsafe_path")
        if passive:
            if _file_state(locked) != _file_state(before):
                fail("unsafe_path")
        elif locked.st_size == 0:
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, b"\0")
            os.fsync(fd)
        os.lseek(fd, 0, os.SEEK_SET)
        if os.read(fd, 2) != b"\0":
            fail("application_binding_mismatch")
        yield
        if passive:
            current = inspect_path(path)
            if (current is None or _file_state(current) != _file_state(before)
                    or _file_state(os.fstat(fd)) != _file_state(before)):
                fail("unsafe_path")
    except OSError:
        # The protected publication body can raise an OSError as well as the
        # lock itself. Preserve that diagnostic locally, not in public errors.
        _LOG.exception("Storage lock or protected operation failed")
        fail("storage_unavailable")
    finally:
        try:
            if acquired:
                if os.name == "nt":
                    import msvcrt
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            _LOG.exception("Storage lock release failed")
            fail("storage_unavailable")
        finally:
            try:
                os.close(fd)
            except OSError:
                _LOG.exception("Storage lock close failed")
                fail("storage_unavailable")


def verify_application(root, expected=None):
    value = read_marker(root / "application.json", "application")
    actual_path = canonical_path_text(str(root), platform_name())
    if (value["platform"] != platform_name() or value["root_path"] != actual_path
            or value["directory_identity"] != directory_identity(root)
            or (expected is not None and canonical_json(value) != expected)):
        fail("application_binding_mismatch")
    coordination = inspect_path(root / ".storage.lock")
    if coordination is None:
        fail("storage_unavailable")
    if not stat.S_ISREG(coordination.st_mode) or coordination.st_nlink != 1:
        fail("unsafe_path")
    if coordination.st_size != 1:
        fail("storage_unavailable")
    return value

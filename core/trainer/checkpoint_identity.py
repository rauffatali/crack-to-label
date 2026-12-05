"""Transient identity of opaque managed bytes, without checkpoint deserialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Callable


CHECKPOINT_IDENTITY_SCHEMA_VERSION = 1
CHECKPOINT_IDENTITY_DOMAIN = "trainer_managed_checkpoint_content_identity_v1"
CHECKPOINT_ARTIFACT_KIND = "opaque_checkpoint_file"
CHUNK_BYTES = 1024 * 1024
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_FIELDS = {"schema_version", "artifact_kind", "byte_count", "sha256",
           "checkpoint_content_id", "checkpoint_content_digest"}


class CheckpointIdentityError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _invalid():
    raise CheckpointIdentityError("invalid_checkpoint_identity", "The checkpoint content identity is invalid.")


def canonical_json(value) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, RecursionError):
        _invalid()


def strict_json(value):
    """Decode JSON without duplicate keys or non-finite constants."""
    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                _invalid()
            result[key] = item
        return result

    def constant(_):
        _invalid()

    try:
        if type(value) is bytes:
            value = value.decode("utf-8")
        if type(value) is not str:
            _invalid()
        return json.loads(value, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, TypeError, UnicodeError, RecursionError):
        _invalid()


def _descriptor(byte_count, sha256):
    return {"domain": CHECKPOINT_IDENTITY_DOMAIN,
            "schema_version": CHECKPOINT_IDENTITY_SCHEMA_VERSION,
            "artifact_kind": CHECKPOINT_ARTIFACT_KIND,
            "byte_count": byte_count, "sha256": sha256}


@dataclass(frozen=True)
class ManagedCheckpointContentIdentity:
    schema_version: int
    artifact_kind: str
    byte_count: int
    sha256: str
    checkpoint_content_id: str
    checkpoint_content_digest: str

    def __post_init__(self):
        if type(self.schema_version) is not int:
            _invalid()
        if self.schema_version != CHECKPOINT_IDENTITY_SCHEMA_VERSION:
            raise CheckpointIdentityError("unsupported_checkpoint_identity_schema",
                                          "The checkpoint identity schema is unsupported.")
        if type(self.artifact_kind) is not str or self.artifact_kind != CHECKPOINT_ARTIFACT_KIND:
            _invalid()
        if type(self.byte_count) is not int or self.byte_count < 0:
            _invalid()
        for value in (self.sha256, self.checkpoint_content_id, self.checkpoint_content_digest):
            if type(value) is not str or _SHA.fullmatch(value) is None:
                _invalid()
        expected = hashlib.sha256(canonical_json(_descriptor(self.byte_count, self.sha256))).hexdigest()
        if self.checkpoint_content_id != self.checkpoint_content_digest or self.checkpoint_content_digest != expected:
            raise CheckpointIdentityError("checkpoint_identity_digest_mismatch",
                                          "The checkpoint identity digest does not match.")

    def to_dict(self):
        return asdict(self)


def checkpoint_identity_from_dict(value) -> ManagedCheckpointContentIdentity:
    if type(value) is not dict or set(value) != _FIELDS:
        _invalid()
    return ManagedCheckpointContentIdentity(**value)


def checkpoint_identity_from_json(value) -> ManagedCheckpointContentIdentity:
    return checkpoint_identity_from_dict(strict_json(value))


def checkpoint_content_identity(byte_count: int, sha256: str) -> ManagedCheckpointContentIdentity:
    digest = hashlib.sha256(canonical_json(_descriptor(byte_count, sha256))).hexdigest()
    return ManagedCheckpointContentIdentity(CHECKPOINT_IDENTITY_SCHEMA_VERSION, CHECKPOINT_ARTIFACT_KIND,
                                            byte_count, sha256, digest, digest)


def _state(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def _binding_state(info):
    # Windows path and handle APIs can expose different ctime semantics.
    return _state(info)[:-1]


def _changed():
    raise CheckpointIdentityError("checkpoint_changed_during_identity",
                                  "The managed checkpoint changed during identity creation.")


def identify_managed_checkpoint(reference: str, *, resolve_reference: Callable[[str], Path]):
    return _read_managed_checkpoint(reference, resolve_reference=resolve_reference)[0]


def read_managed_checkpoint(reference: str, *, resolve_reference: Callable[[str], Path], limit: int):
    """Capture the same bounded bytes that were used to create the identity."""
    if type(limit) is not int or limit <= 0:
        _invalid()
    return _read_managed_checkpoint(reference, resolve_reference=resolve_reference, limit=limit)


def _read_managed_checkpoint(reference, *, resolve_reference, limit=None):
    """Verify detectable changes through a final handle sample after path validation.

    The resolver must reject aliases. Subsequent mutations are future state.
    """
    path = resolve_reference(reference)
    try:
        before_path = path.lstat()
        # Nonblocking open prevents a substituted FIFO from stalling before fstat.
        flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_NONBLOCK", 0))
        descriptor = os.open(path, flags)
        try:
            stream = os.fdopen(descriptor, "rb")
        except BaseException:
            os.close(descriptor)
            raise
        with stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or _binding_state(before) != _binding_state(before_path):
                _changed()
            if limit is not None and before.st_size > limit:
                raise CheckpointIdentityError("checkpoint_too_large", "The managed checkpoint exceeds the Trainer limit.")
            digest = hashlib.sha256()
            chunks = [] if limit is not None else None
            byte_count = 0
            while True:
                chunk = stream.read(CHUNK_BYTES)
                if not chunk:
                    break
                byte_count += len(chunk)
                if byte_count > before.st_size:
                    _changed()
                digest.update(chunk)
                if chunks is not None:
                    chunks.append(chunk)
            after = os.fstat(stream.fileno())
            if _state(before) != _state(after) or byte_count != before.st_size:
                _changed()
            try:
                final_path = resolve_reference(reference)
                final = final_path.lstat()
            except (CheckpointIdentityError, OSError):
                _changed()
            if (final_path != path or _binding_state(final) != _binding_state(after)
                    or _state(final) != _state(before_path)):
                _changed()
            final_handle = os.fstat(stream.fileno())
            if _state(final_handle) != _state(after):
                _changed()
    except FileNotFoundError:
        _changed()
    except OSError as exc:
        raise CheckpointIdentityError("checkpoint_unreadable",
                                      "The managed checkpoint cannot be read safely.") from exc
    identity = checkpoint_content_identity(byte_count, digest.hexdigest())
    return identity, b"".join(chunks) if chunks is not None else None

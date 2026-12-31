"""Acquire only catalog-pinned bytes; never deserialize weights in the API."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import threading
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import uuid

from core.trainer.checkpoint_identity import CheckpointIdentityError, read_managed_checkpoint
from core.trainer.paths import TrainerPathError, inspect_path
from models.ultralytics.train.checkpoint_catalog import CHECKPOINTS, RELEASE

from . import custom_model_uploads as uploads


class AcquisitionError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


_lock = threading.Lock()
_CHUNK = 1 << 20


class _ReleaseRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if (target.scheme != "https" or target.hostname not in
                ("github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com")
                or target.username is not None or target.password is not None
                or target.port not in (None, 443)):
            raise AcquisitionError("checkpoint_download_redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(model, pin):
    url = f"https://github.com/ultralytics/assets/releases/download/{RELEASE}/{model}"
    deadline = time.monotonic() + 180
    data = bytearray()
    opener = build_opener(_ReleaseRedirect())
    try:
        with opener.open(Request(url, headers={"User-Agent": "Crack-to-Label Trainer",
                                              "Accept-Encoding": "identity"}), timeout=15) as stream:
            while True:
                if time.monotonic() > deadline:
                    raise AcquisitionError("checkpoint_download_timeout")
                chunk = stream.read(min(_CHUNK, pin.byte_count - len(data) + 1))
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > pin.byte_count:
                    raise AcquisitionError("checkpoint_download_size")
    except OSError as exc:
        raise AcquisitionError("checkpoint_download_failed") from exc
    return bytes(data)


def _verified(data, pin):
    return len(data) == pin.byte_count and hashlib.sha256(data).hexdigest() == pin.sha256


def _safe_file(path):
    info = inspect_path(path)
    if info is None:
        raise CheckpointIdentityError("checkpoint_not_found", "Checkpoint is missing.")
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve(strict=True) != path:
        raise AcquisitionError("unsafe_checkpoint_path")
    return path


def _read(path, pin):
    info = inspect_path(path)
    if info is None:
        return None
    _safe_file(path)
    if info.st_size != pin.byte_count:
        return None
    identity, data = read_managed_checkpoint(str(path), resolve_reference=lambda _: _safe_file(path),
                                             limit=pin.byte_count)
    return data if (identity.byte_count, identity.sha256) == (pin.byte_count, pin.sha256) else None


def _directory(path):
    info = inspect_path(path)
    if info is not None and not stat.S_ISDIR(info.st_mode):
        raise AcquisitionError("unsafe_checkpoint_path")
    path.mkdir(parents=True, exist_ok=True)
    if not stat.S_ISDIR(inspect_path(path).st_mode) or path.resolve(strict=True) != path:
        raise AcquisitionError("unsafe_checkpoint_path")


def _publish(path, data):
    """No-clobber publication in the same directory; clean only our staging file."""
    _directory(path.parent)
    temp = path.parent / (".ctl-catalog-" + uuid.uuid4().hex + ".tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # A concurrent inference download or external file is never overwritten.
        try:
            os.link(temp, path)
        except FileExistsError:
            pass
    finally:
        temp.unlink(missing_ok=True)


def acquire(model, *, weights_root, managed_root):
    pin = CHECKPOINTS.get(model)
    if pin is None:
        raise AcquisitionError("checkpoint_model_unsupported")
    weights_root, managed_root = Path(weights_root), Path(managed_root)
    # Stable managed identity, compatible with every existing submission reader.
    key = hashlib.sha256(("trainer-catalog-v1:" + pin.sha256).encode("ascii")).hexdigest()[:32]
    managed = managed_root / (key + ".pt")
    source = weights_root / model
    try:
        with _lock:
            # A cooperating publisher briefly has a second link to its
            # staging inode. Read retained identity only after its transaction.
            if inspect_path(managed_root) is not None:
                with uploads.managed_storage_lock(managed_root):
                    data = _read(managed, pin)
                    if data is not None:
                        return "managed:" + managed.name
                    if inspect_path(managed) is not None:
                        raise AcquisitionError("checkpoint_cache_conflict")
            data = _read(source, pin)
            if data is None:
                data = _download(model, pin)
                if not _verified(data, pin):
                    raise AcquisitionError("checkpoint_digest_mismatch")
                if inspect_path(source) is None:
                    _publish(source, data)
            # Share the existing upload quota and lock. No new reference type or
            # weaker checkpoint authority is introduced.
            policy = uploads.upload_policy_from_environment()
            with uploads.managed_storage_lock(managed_root):
                # A concurrent catalog request may have published the same
                # verified identity while this process was obtaining bytes.
                if _read(managed, pin) is not None:
                    return "managed:" + managed.name
                if inspect_path(managed) is not None:
                    raise AcquisitionError("checkpoint_cache_conflict")
                if (len(data) > policy.max_file_bytes or
                        uploads._managed_usage(managed_root) + len(data) > policy.max_managed_bytes):
                    raise AcquisitionError("checkpoint_storage_quota")
                _publish(managed, data)
                if _read(managed, pin) is None:
                    raise AcquisitionError("checkpoint_cache_conflict")
            return "managed:" + managed.name
    except (OSError, TrainerPathError, CheckpointIdentityError) as exc:
        raise AcquisitionError("checkpoint_storage_unavailable") from exc

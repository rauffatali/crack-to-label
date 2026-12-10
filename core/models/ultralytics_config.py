"""Prepare the pinned inference framework's storage before its first import.

Ultralytics 8.4.2 (uv.lock) snapshots settings into module-level Paths at
import time. Updating its settings afterward cannot change those constants.
This is the Annotator configuration only, not the Trainer worker settings.
"""

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import stat
import tempfile
import uuid

from core.models.weights import ensure_weights_dir
from core.storage import StorageError, ownership, paths
from core.storage.resources import resource_directory


_SETTINGS_VERSION = "0.0.6"
_FRAMEWORK_VERSION = "8.4.2"
_SETTINGS_LIMIT = 65536


def _storage_settings(config):
    weights = ensure_weights_dir()
    # Framework incidental data and run paths are not Trainer namespaces.
    datasets = paths.canonical_directory(config / "datasets", must_exist=False)
    runs = paths.canonical_directory(config / "runs", must_exist=False)
    return {"weights_dir": str(weights), "datasets_dir": str(datasets), "runs_dir": str(runs)}


def _defaults(storage):
    # The complete locked SettingsManager schema is required; incomplete
    # settings would cause Ultralytics to reset to installation-relative paths.
    return {
        "settings_version": _SETTINGS_VERSION,
        **storage,
        "uuid": hashlib.sha256(str(uuid.getnode()).encode()).hexdigest(),
        "sync": True, "api_key": "", "openai_api_key": "",
        "clearml": True, "comet": True, "dvc": True, "hub": True,
        "mlflow": True, "neptune": True, "raytune": True,
        "tensorboard": False, "wandb": False, "vscode_msg": True,
        "openvino_msg": True,
    }


def _file_state(info):
    if info is None:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        paths.fail("unsafe_path")
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)


def _read_settings(path):
    before = _file_state(paths.inspect_path(path))
    if before is None:
        return None, None
    if before[3] > _SETTINGS_LIMIT:
        paths.fail("unsupported_storage_schema")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                 | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        if _file_state(os.fstat(stream.fileno())) != before:
            paths.fail("unsafe_path")
        raw = stream.read(_SETTINGS_LIMIT + 1)
        if _file_state(os.fstat(stream.fileno())) != before:
            paths.fail("unsafe_path")
    if len(raw) > _SETTINGS_LIMIT or _file_state(paths.inspect_path(path)) != before:
        paths.fail("unsafe_path")

    def unique_pairs(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                paths.fail("unsupported_storage_schema")
            value[key] = item
        return value

    try:
        value = json.loads(raw, object_pairs_hook=unique_pairs)
    except (UnicodeError, ValueError, RecursionError):
        paths.fail("unsupported_storage_schema")
    return value, before


def _write_settings(path, value, before):
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    if len(encoded) > _SETTINGS_LIMIT:
        paths.fail("unsupported_storage_schema")
    owner = paths.directory_identity(path.parent)
    fd, filename = tempfile.mkstemp(prefix=".ctl-settings-", suffix=".tmp", dir=path.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if paths.directory_identity(path.parent) != owner or _file_state(paths.inspect_path(path)) != before:
            paths.fail("unsafe_path")
        os.replace(temporary, path)
        ownership.sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def configure_ultralytics() -> Path:
    """Select and initialize owned framework settings, without importing it."""
    config = resource_directory("ultralytics", create=True)
    for name in ("settings.json", "persistent_cache.json"):
        _file_state(paths.inspect_path(config / name))
    os.environ["YOLO_CONFIG_DIR"] = str(config.parent)
    try:
        version = metadata.version("ultralytics")
    except metadata.PackageNotFoundError:
        # Optional inference dependency is absent; the caller handles ImportError.
        return config
    if version != _FRAMEWORK_VERSION:
        # Never seed a potentially incompatible schema or allow an unqualified
        # dependency to reset this file and restore repository-relative paths.
        paths.fail("unsupported_storage_schema")
    storage = _storage_settings(config)
    with ownership.initialization_lock(config, create=True):
        settings = config / "settings.json"
        existing, before = _read_settings(settings)
        defaults = _defaults(storage)
        if before is None:
            desired = defaults
        else:
            if (type(existing) is not dict or set(existing) != set(defaults)
                    or existing.get("settings_version") != _SETTINGS_VERSION
                    or any(type(existing[key]) is not type(defaults[key]) for key in defaults)):
                paths.fail("unsupported_storage_schema")
            # Preserve credentials, UUID and all other framework preferences.
            desired = {**existing, **storage}
        if existing != desired:
            _write_settings(settings, desired, before)
    return config


def bind_ultralytics_weights(config: Path) -> None:
    """Verify the already-initialized framework, never mutate live globals."""
    from ultralytics.utils import DATASETS_DIR, RUNS_DIR, SETTINGS, USER_CONFIG_DIR, WEIGHTS_DIR

    if Path(USER_CONFIG_DIR).resolve() != config:
        raise StorageError("application_binding_mismatch")
    storage = _storage_settings(config)
    constants = {"weights_dir": WEIGHTS_DIR, "datasets_dir": DATASETS_DIR, "runs_dir": RUNS_DIR}
    if any(SETTINGS.get(key) != value or Path(constants[key]) != Path(value)
           for key, value in storage.items()):
        raise StorageError("application_binding_mismatch")

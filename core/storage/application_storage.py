"""Explicit application-root ownership; no existing service is redirected here."""

from dataclasses import dataclass
import time

from . import ownership as _owner
from . import paths as _paths


def _context(root, marker):
    value = object.__new__(ApplicationStorage)
    object.__setattr__(value, "_root", root)
    object.__setattr__(value, "_marker", _paths.canonical_json(marker))
    return value


@dataclass(frozen=True, slots=True, init=False)
class ApplicationStorage:
    _root: object
    _marker: bytes

    def __new__(cls, *args, **kwargs):
        raise TypeError("Use ApplicationStorage.initialize or ApplicationStorage.open.")

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Storage contexts cannot be subclassed.")

    @property
    def root(self):
        return self._root

    @property
    def application_id(self):
        return self.to_dict()["application_id"]

    def to_dict(self):
        return _owner.decode_marker(self._marker, "application")

    def to_json(self):
        return _paths.canonical_json(self.to_dict()).decode("utf-8")

    def _verify(self):
        if type(self) is not ApplicationStorage:
            _paths.fail("invalid_storage_value")
        marker = ApplicationStorage.to_dict(self)
        root = _paths.canonical_directory(self._root)
        if _paths.canonical_path_text(str(root), _paths.platform_name()) != marker["root_path"]:
            _paths.fail("application_binding_mismatch")
        return _owner.verify_application(root, self._marker)

    @classmethod
    def initialize(cls, *, root_override=None, uuid_factory=None):
        if cls is not ApplicationStorage:
            _paths.fail("invalid_storage_value")
        if uuid_factory is not None and not callable(uuid_factory):
            _paths.fail("invalid_storage_value")
        root = _paths.resolve_application_root(root_override=root_override)
        _paths.ensure_directory(root)
        try:
            names = {p.name for p in root.iterdir()}
        except OSError:
            _paths.fail("storage_unavailable")
        if "application.json" in names:
            _owner.verify_application(root)
        elif names - {".storage.lock", ".application.json.pending"}:
            _paths.fail("application_binding_mismatch")
        eligible = not names
        deadline = time.monotonic() + 5.0
        while True:
            with _owner.initialization_lock(root, create=True):
                if _paths.inspect_path(root / "application.json") is not None:
                    marker = _owner.verify_application(root)
                    break
                current = {p.name for p in root.iterdir()}
                if not eligible:
                    if current != {".storage.lock"}:
                        _paths.fail("storage_unavailable")
                else:
                    if current != {".storage.lock"}:
                        _paths.fail("application_binding_mismatch")
                    if uuid_factory is None:
                        import uuid
                        identity = uuid.uuid4()
                    else:
                        identity = uuid_factory()
                    import uuid
                    if type(identity) is not uuid.UUID or identity.version != 4 or identity.variant != uuid.RFC_4122:
                        _paths.fail("invalid_storage_value")
                    marker = {"schema_version": 1, "application_id": identity.hex,
                              "platform": _paths.platform_name(),
                              "root_path": _paths.canonical_path_text(str(root), _paths.platform_name()),
                              "directory_identity": _paths.directory_identity(root)}
                    _owner.publish_marker(root / "application.json", marker, "application")
                    marker = _owner.verify_application(root)
                    break
            # A waiter can acquire the new lock before its creating initializer.
            if time.monotonic() >= deadline:
                _paths.fail("storage_unavailable")
            time.sleep(0.01)
        return _context(root, marker)

    @classmethod
    def open(cls, *, root_override=None):
        if cls is not ApplicationStorage:
            _paths.fail("invalid_storage_value")
        root = _paths.resolve_application_root(root_override=root_override)
        if _paths.inspect_path(root) is None:
            _paths.fail("storage_unavailable")
        return _context(root, _owner.verify_application(root))

    def register_project(self, project_root):
        from .project_storage import register_project
        return register_project(self, project_root)

    def open_project(self, scope_id):
        from .project_storage import open_project
        return open_project(self, scope_id)

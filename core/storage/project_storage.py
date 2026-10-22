"""Project provenance can be reopened without consulting the source project."""

from dataclasses import dataclass

from . import ownership as _owner
from . import paths as _paths


@dataclass(frozen=True, slots=True, init=False)
class ProjectStorage:
    _root: object
    _marker: bytes

    def __new__(cls, *args, **kwargs):
        raise TypeError("Use application.register_project or application.open_project.")

    def __init_subclass__(cls, **kwargs):
        raise TypeError("Storage contexts cannot be subclassed.")

    @property
    def root(self):
        return self._root

    @property
    def scope_id(self):
        return self.to_dict()["scope_id"]

    @property
    def project_root(self):
        from pathlib import Path
        return Path(self.to_dict()["project_root"])

    def to_dict(self):
        return _owner.decode_marker(self._marker, "project")

    def to_json(self):
        return _paths.canonical_json(self.to_dict()).decode("utf-8")

    def provider_dataset_destination(self):
        """Capture noncreating authority for the fixed provider preparation namespace."""
        from core.trainer.provider_dataset_publication import _destination
        return _destination(self)

    @property
    def trainer_root(self):
        """Validate owned provenance without consulting the source project."""
        from pathlib import Path
        if type(self) is not ProjectStorage or type(self._root) is not type(Path()):
            _paths.fail("invalid_storage_value")
        marker = self.to_dict()
        app_root = self._root.parents[2]
        app = _owner.verify_application(app_root)
        if (self._root != app_root / "projects" / "v1" / marker["scope_id"]
                or app["application_id"] != marker["application_id"]
                or app["platform"] != marker["platform"]
                or _paths.canonical_json(_owner.read_marker(self._root / "project.json", "project")) != self._marker):
            _paths.fail("project_scope_mismatch")
        return _paths.canonical_directory(self._root / "trainer", must_exist=False)


def _application(application):
    from .application_storage import ApplicationStorage
    if type(application) is not ApplicationStorage:
        _paths.fail("invalid_storage_value")
    return ApplicationStorage._verify(application)


def _load(application, scope_id, app_marker):
    root = application.root / "projects" / "v1" / scope_id
    info = _paths.inspect_path(root)
    if info is None:
        _paths.fail("project_not_found")
    _paths.directory_identity(root)
    marker = _owner.read_marker(root / "project.json", "project")
    if (marker["application_id"] != app_marker["application_id"]
            or marker["platform"] != app_marker["platform"] or marker["scope_id"] != scope_id):
        _paths.fail("project_scope_mismatch")
    value = object.__new__(ProjectStorage)
    object.__setattr__(value, "_root", root)
    object.__setattr__(value, "_marker", _paths.canonical_json(marker))
    return value


def open_project(application, scope_id):
    _paths.validate_scope_id(scope_id)
    return _load(application, scope_id, _application(application))


def register_project(application, project_root):
    source = _paths.canonical_directory(project_root)
    app_marker = _application(application)
    _paths.reject_overlap(application.root, source)
    source_identity = _paths.directory_identity(source)
    text = _paths.canonical_path_text(str(source), app_marker["platform"])
    scope_id = _paths.project_scope_id(text, app_marker["platform"])
    with _owner.initialization_lock(application.root):
        app_marker = _application(application)
        if _paths.directory_identity(source) != source_identity:
            _paths.fail("project_scope_mismatch")
        base = application.root / "projects" / "v1"
        _paths.ensure_directory(base)
        root = base / scope_id
        existing = _paths.inspect_path(root)
        if existing is not None:
            if _paths.inspect_path(root / "project.json") is None:
                _paths.fail("project_scope_mismatch")
            return _load(application, scope_id, app_marker)
        _paths.ensure_directory(root)
        marker = {"schema_version": 1, "application_id": app_marker["application_id"],
                  "scope_id": scope_id, "platform": app_marker["platform"], "project_root": text}
        _owner.publish_marker(root / "project.json", marker, "project")
        return _load(application, scope_id, app_marker)

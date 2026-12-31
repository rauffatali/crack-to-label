"""Read-only projection of owned Model Lakes. Never follow a source dataset path."""

import os

from core.storage import ApplicationStorage, StorageError, paths
from . import training_runtime as native
from .model_lake import ModelLake, ModelLakeError
from .training_run import TrainingRunError

MAX_PROJECTS = 128
MAX_ROWS = 512
MAX_RESPONSE_BYTES = 8 << 20
MAX_VERIFY_BYTES = 2 << 30
_ERRORS = (StorageError, TrainingRunError, ModelLakeError, OSError)


def discover(project_row, *, include_weights=False):
    root = paths.resolve_application_root()
    versions, issues = [], []
    result = {"versions": versions, "issues": issues, "truncated": False}
    if include_weights:
        result["weights"] = []
    if paths.inspect_path(root) is None:
        return result
    app = ApplicationStorage.open(root_override=root)
    base = root / "projects" / "v1"
    if paths.inspect_path(base) is None:
        return result

    names = []
    with native._pin(base) as directory:
        with os.scandir(directory.fd if directory.fd is not None else base) as entries:
            for entry in entries:
                if len(names) >= MAX_PROJECTS:
                    result["truncated"] = True
                    break
                names.append(entry.name)
        directory.check()

    remaining, verify = MAX_RESPONSE_BYTES, MAX_VERIFY_BYTES
    for name in sorted(names):
        scope = None
        try:
            paths.validate_scope_id(name)
            scope = name
            lake = ModelLake(app.open_project(scope))
            rows = []
            with lake._locked() as directory:
                state = lake._read(directory)
                verified = {}
                for item in state["versions"].values():
                    if item["status"] == "unregistered":
                        continue
                    if len(versions) + len(rows) >= MAX_ROWS:
                        result["truncated"] = True
                        break
                    source = item["source"]
                    digest = source["sha256"]
                    if digest not in verified and item["status"] != "rejected" and verify >= source["bytes"]:
                        verify -= source["bytes"]
                        try:
                            lake._verify_version(directory, item)
                            verified[digest] = "verified"
                        except _ERRORS:
                            verified[digest] = "artifact_invalid"
                    row = project_row(lake.project, state, item, verified.get(digest, "verify_on_load"))
                    size = len(paths.canonical_json(row))
                    if size > remaining:
                        result["truncated"] = True
                        break
                    remaining -= size
                    rows.append(row)
                if include_weights:
                    from .model_intake import TENSOR_ORIGINS
                    for entry in state.get("intake", {}).values():
                        if entry["origin"]["kind"] not in TENSOR_ORIGINS:
                            continue
                        row = {key: entry[key] for key in ("id", "name", "sha256")}
                        row.update(source_scope=scope, source_label=lake.project.project_root.name,
                                   revision=state["revision"])
                        size = len(paths.canonical_json(row))
                        if size > remaining or len(result["weights"]) >= MAX_ROWS:
                            result["truncated"] = True
                            break
                        remaining -= size
                        result["weights"].append(row)
            versions.extend(rows)
        except _ERRORS as error:
            issues.append({"source_scope": scope, "code": getattr(error, "code", "storage_unavailable")})
        if remaining <= 0 or len(versions) >= MAX_ROWS:
            result["truncated"] = True
            break
    return result

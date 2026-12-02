"""Noncreating adapters over the existing persisted TrainingRun authority."""

import hashlib

from fastapi import HTTPException
from core.storage import ApplicationStorage, StorageError
from core.storage import paths
from core.trainer import training_run as domain
from core.trainer.training_run_store import TrainingRunStore
from ..schemas import TrainerRunRecord, TrainerRunEvent


def invalid():
    raise HTTPException(422, detail={"code": "invalid_run_query",
                                    "message": "The run query is invalid."})


def validate(scope, run_id=None, cursor=None, limit="100", sequence="0"):
    if type(scope) is not str or not domain._SHA.fullmatch(scope):
        invalid()
    for value in (run_id, cursor):
        if value is not None and (type(value) is not str or not domain._UUID.fullmatch(value)):
            invalid()
    for value, low, high in ((limit, 1, 100), (sequence, 0, 65535)):
        if (type(value) is not str or len(value) > 5
                or not value.isascii() or not value.isdecimal()
                or str(int(value)) != value or not low <= int(value) <= high):
            invalid()
    return int(limit), int(sequence)


def _error(exc):
    code = exc.code
    if code in {"project_not_found", "run_store_not_found", "run_not_found"}:
        status, public = 404, "run_not_found"
    elif code in {"storage_unavailable", "run_store_unavailable"}:
        status, public = 503, "run_storage_unavailable"
    else:
        status, public = 409, "run_storage_conflict"
    raise HTTPException(status, detail={"code": public,
                                       "message": "Run history cannot be read."}) from exc


def _store(scope):
    root = paths.resolve_application_root()
    if paths.inspect_path(root) is None:
        raise HTTPException(404, detail={"code": "run_not_found",
                                        "message": "Run history cannot be read."})
    application = ApplicationStorage.open(root_override=root)
    return TrainingRunStore.open(project=application.open_project(scope))


def project_run(run):
    value = run.to_dict()
    names = ("run_id", "execution_kind", "state", "revision", "last_event_sequence",
             "created_at", "updated_at", "started_at", "finished_at",
             "cancel_requested_at", "progress", "result", "error")
    projected = {name: value[name] for name in names}
    projected["plan_id"] = run.plan_id
    projected["process_exit"] = value["launch"]["process_exit"] if value["launch"] else None
    return TrainerRunRecord.model_validate(projected)


def project_event(event):
    value = event.to_dict()
    kind = value["kind"]
    allowed = {"progress_updated": ("progress",), "execution_terminal": ("state", "result", "error"),
               "process_exit_observed": ("process_exit",)}.get(kind, ())
    return TrainerRunEvent.model_validate({
        **{name: value[name] for name in ("run_id", "sequence", "timestamp", "kind")},
        "payload": {name: value["payload"][name] for name in allowed},
    })


def read_runs(scope, *, run_id=None, cursor=None, limit="100", sequence="0", events=False):
    size, after = validate(scope, run_id, cursor, limit, sequence)
    try:
        store = _store(scope)
        if run_id is None:
            rows = store.list_runs(after_run_id=cursor, limit=size + 1)
            items = [project_run(row) for row in rows[:size]]
            return {"project_scope": scope, "items": items, "has_more": len(rows) > size,
                    "next_after_run_id": items[-1].run_id if len(rows) > size else None}
        if not events:
            return {"project_scope": scope, "run": project_run(store.get(run_id))}
        rows = store.events(run_id, after_sequence=after, limit=size + 1)
        items = [project_event(row) for row in rows[:size]]
        return {"project_scope": scope, "run_id": run_id, "items": items,
                "has_more": len(rows) > size,
                "next_after_sequence": items[-1].sequence if len(rows) > size else None}
    except (StorageError, domain.TrainingRunError) as exc:
        _error(exc)


def read_artifacts(scope, run_id):
    from core.trainer import training_runtime as native, training_workspace as workspace

    validate(scope, run_id)
    try:
        store = _store(scope)
        run = store.get(run_id).to_dict()
        if run["state"] != "SUCCEEDED" or run["execution_kind"] != domain.PROVIDER_KIND:
            raise HTTPException(404, detail={"code": "artifacts_not_found"})
        with native._pin(store._root) as root, root.child("work") as work, work.child(run_id) as directory:
            owner = domain._decode(workspace._read(directory, "owner.json", 8192))
            owner_expected = {"run_id": run_id, "scope_id": scope, "store_id": run["store_id"],
                              "launch_nonce": run["launch"]["nonce"],
                              "controller_id": run["launch"]["controller_id"], "identity": directory.identity,
                              "request_sha256": run["executor_identity"]["request_sha256"]}
            if any(owner.get(key) != value for key, value in owner_expected.items()):
                domain._fail("ownership_unverified")
            rows = workspace.inventory(directory)
            digest = hashlib.sha256(domain._canonical([list(row) for row in rows])).hexdigest()
            if digest != run["result"]["output_sha256"]:
                domain._fail("provider_output_invalid")
            roles = {f"artifacts/{name}": role for role, name, _ in workspace.ARTIFACT_ROLES}
            return {"output_sha256": digest, "items": [
                {"role": roles[name], "bytes": size, "sha256": sha} for name, size, sha in rows if name in roles
            ]}
    except (StorageError, domain.TrainingRunError) as exc:
        _error(exc)
    except OSError as exc:
        raise HTTPException(409, detail={"code": "run_storage_conflict"}) from exc

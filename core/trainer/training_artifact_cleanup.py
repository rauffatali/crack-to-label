"""Preview-bound cleanup of redundant inputs and caches, not experiment deletion."""

from . import training_history_archive as archive, training_history_deletion as deletion
from . import training_run as domain, training_runtime as native
from . import training_submission_store as submissions
from . import training_workspace_reclamation as cleanup, storage_reclamation as reclamation
from .model_lake import ModelLake
from .storage_resources import StorageResourceError, _run_state
from .training_run_store import TrainingRunStore


def _fail(code):
    raise StorageResourceError(code)


def _proposal(project, store, state, lake, entries, revision):
    entries = deletion._entries(entries)
    if state["revision"] != revision or state.get("pending"):
        _fail("reclamation_preview_stale")
    selected, selected_receipts = deletion._ids(entries)
    removed, removed_receipts = archive.deleted_ids(archive._public(state))
    if (len(selected) != len(entries) or selected & removed
            or selected_receipts & removed_receipts):
        _fail("reclamation_unavailable")
    archive._validate_attempts(store, entries)
    runs, receipts = _run_state(project, store)
    result = {"project_scope": project.scope_id, "expected_revision": revision,
              "entries": entries, "resources": [], "blockers": [],
              "reclaimable_bytes": 0, "preview_token": None}
    def block(code, identifier):
        result["blockers"].append({"code": code, "id": identifier})
    for run in runs:
        if run["state"] in {"CREATED", "STARTING", "RUNNING", "CANCEL_REQUESTED", "INTERRUPTED"}:
            block("execution_not_terminal", run["run_id"])
    for receipt in receipts:
        if receipt["phase"] in {"accepted", "preparing"} and receipt["submission_id"] not in removed_receipts:
            block("pending_preparation", receipt["submission_id"])
    chosen = sorted((run for run in runs if run["run_id"] in selected), key=lambda run: run["run_id"])
    if len(chosen) != len(selected):
        _fail("reclamation_unavailable")
    for run in chosen:
        if run["state"] != "SUCCEEDED" or run["execution_kind"] != domain.PROVIDER_KIND:
            block("reclamation_unavailable", run["run_id"])
    if result["blockers"]:
        return result, []
    plans = []
    for run in chosen:
        identifier = run["run_id"]
        with cleanup._folder(store, identifier) as directory:
            existing = cleanup.proof(directory, run)
            if existing is not None and not cleanup.preserves_weights(existing[1]):
                block("checkpoint_payload_previously_reclaimed", identifier)
                continue
            if existing is not None and existing[0] == "reclaimed":
                result["resources"].append({"run_id": identifier, "files": 0,
                                            "logical_bytes": 0, "state": "cleared"})
                continue
            encoded, leaves = cleanup._capture(directory, run, preserve_weights=True)
            result["resources"].append({"run_id": identifier, "files": len(leaves),
                "logical_bytes": sum(row[1] for row in leaves),
                "state": "interrupted" if existing else "retained"})
            # Resume the durable marker even if the last file was already removed.
            if leaves or existing:
                plans.append((run, encoded, leaves))
    result["reclaimable_bytes"] = sum(row["logical_bytes"] for row in result["resources"])
    if plans and not result["blockers"]:
        result["preview_token"] = archive._digest(["trainer-clear-artifacts-v1", project.scope_id,
            revision, lake["revision"], entries, [(run["run_id"], encoded.decode(), leaves)
                                                   for run, encoded, leaves in plans]])
    return result, plans


def preview(project, *, expected_revision, entries):
    store = TrainingRunStore.open(project=project, inspect_pending=True)
    lake = ModelLake(project)
    with lake._locked() as lake_dir, archive._directory(project) as directory:
        state = archive._read(project, store, directory)
        return _proposal(project, store, state, lake._read(lake_dir), entries, expected_revision)[0]


def confirm(project, *, expected_revision, entries, preview_token):
    domain._sha(preview_token)
    store = TrainingRunStore.open(project=project, writable=True, inspect_pending=True)
    lake = ModelLake(project)
    with submissions.lease(store), native._prepare_lease(store) as prepared, prepared.acquire(timeout=0):
        with lake._locked(create=True) as lake_dir, archive._directory(project) as directory:
            state = archive._read(project, store, directory)
            proposal, plans = _proposal(project, store, state, lake._read(lake_dir), entries, expected_revision)
            if not plans or proposal["preview_token"] != preview_token:
                _fail("reclamation_preview_stale")
            for run, encoded, leaves in plans:
                with cleanup._folder(store, run["run_id"]) as folder:
                    if cleanup._capture(folder, run, preserve_weights=True) != (encoded, leaves):
                        _fail("reclamation_preview_stale")
                    reclamation._publish_marker(folder, cleanup.STARTED, encoded, pending=cleanup.PENDING)
                    try:
                        for name, size, digest, identity in leaves:
                            with cleanup._file_parent(folder, name) as (parent, leaf):
                                reclamation._remove_asset(parent, leaf, size, digest, identity)
                        reclamation._publish_marker(folder, cleanup.COMPLETE, encoded, pending=cleanup.PENDING)
                    except OSError:
                        _fail("reclamation_interrupted")
                    verified = cleanup.proof(folder, run)
                    if verified[0] != "reclaimed" or not cleanup.preserves_weights(verified[1]):
                        _fail("reclamation_object_changed")
            return {"project_scope": project.scope_id, "entries": proposal["entries"],
                    "run_ids": [run["run_id"] for run, _, _ in plans],
                    "reclaimed_bytes": proposal["reclaimable_bytes"]}

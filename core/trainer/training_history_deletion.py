"""Irreversible removal of run-owned payloads, with durable deletion commitments.

A deletion is not a mutation of the scientific run store. The archive's
committed pending manifest records the exact files authorized for removal
before any unlink. Interrupted batches must be previewed again, and only
remaining members of that manifest can be removed. Shared publications with retained references, snapshots, registry artifacts,
runtime owners and submission commitments are never within this authority.
"""
from core.storage import paths, ownership

from . import training_history_archive as archive, training_run as domain
from . import training_runtime as native, training_workspace as workspace
from . import training_submission_store as submissions
from .model_lake import ModelLake
from .storage_resources import _run_state, _references
from . import provider_dataset_publication as publications
from .training_initialization import parent_of
from .training_run_store import TrainingRunStore
from .training_verified_output import verify_workspace_owner
from .training_workspace_reclamation import _file_parent, _folder, proof
from . import storage_reclamation as reclamation


def _fail(code):
    archive._fail(code)


def _entries(entries):
    if type(entries) is not list or not 1 <= len(entries) <= 50:
        _fail("history_deletion_invalid")
    for entry in entries:
        archive._entry(entry)
    if len({archive._key(entry) for entry in entries}) != len(entries):
        _fail("history_deletion_invalid")
    return sorted(entries, key=archive._key)


def _ids(entries):
    return archive.deleted_ids({"deleted": entries})


def validate_pending(value):
    if value is None:
        return []
    domain._fields(value, ("entries", "workspaces", "publications") if "publications" in value
                   else ("entries", "workspaces"))
    entries = _entries(value["entries"])
    if entries != value["entries"]:
        _fail("history_deletion_invalid")
    runs, _ = _ids(entries)
    plans = value["workspaces"]
    if type(plans) is not list or len(plans) != len(runs):
        _fail("history_deletion_invalid")
    seen = set()
    for plan in plans:
        domain._fields(plan, ("run_id", "directory", "rows"))
        run_id = plan["run_id"]
        domain._uuid(run_id)
        if run_id not in runs or run_id in seen:
            _fail("history_deletion_invalid")
        seen.add(run_id)
        rows = plan["rows"]
        if type(rows) is not list or len(rows) > workspace.LOCAL_MAX_FILES:
            _fail("history_deletion_invalid")
        if plan["directory"] is None:
            if rows:
                _fail("history_deletion_invalid")
            continue
        domain._identity(plan["directory"])
        names = set()
        for row in rows:
            if type(row) is not list or len(row) != 4:
                _fail("history_deletion_invalid")
            name, size, digest, identity = row
            if (type(name) is not str or name in names
                    or len(name.split("/")) > workspace.MAX_DEPTH + 1
                    or any(not workspace._LEAF.fullmatch(part) or part in {".", ".."}
                           for part in name.split("/"))):
                _fail("history_deletion_invalid")
            names.add(name)
            domain._integer(size, 0, workspace.LOCAL_WORKSPACE_BYTES)
            domain._sha(digest)
            domain._identity(identity)
        if "owner.json" not in names or sum(row[1] for row in rows) > workspace.LOCAL_WORKSPACE_BYTES:
            _fail("history_deletion_invalid")
    prepared = value.get("publications", [])
    if type(prepared) is not list or len(prepared) > publications.MAX_LOCAL_RESERVATIONS:
        _fail("history_deletion_invalid")
    seen = set()
    for item in prepared:
        domain._fields(item, ("id", "marker", "rows"))
        domain._sha(item["id"])
        if item["id"] in seen:
            _fail("history_deletion_invalid")
        seen.add(item["id"])
        marker = domain._decode(item["marker"], limit=8192, depth=6)
        domain._fields(marker, ("schema_version", "scope_id", "publication_id", "manifest_sha256", "directory"))
        if (marker["schema_version"] != 1 or marker["publication_id"] != item["id"]
                or domain._canonical(marker).decode() != item["marker"]):
            _fail("history_deletion_invalid")
        domain._sha(marker["scope_id"])
        domain._sha(marker["manifest_sha256"])
        domain._identity(marker["directory"])
        rows = item["rows"]
        if type(rows) is not list or len(rows) > publications.LOCAL_FILES:
            _fail("history_deletion_invalid")
        names = set()
        for row in rows:
            if type(row) is not list or len(row) != 4:
                _fail("history_deletion_invalid")
            name, size, sha, identity = row
            if (type(name) is not str or not publications._LEAF.fullmatch(name)
                    or name in names or name in {"reservation.json", "manifest.json", "owner.json"}):
                _fail("history_deletion_invalid")
            names.add(name)
            domain._integer(size, 0, publications.LOCAL_DATA_BYTES)
            domain._sha(sha)
            domain._identity(identity)
        if sum(row[1] for row in rows) > publications.LOCAL_DATA_BYTES:
            _fail("history_deletion_invalid")
    return entries


def _capture(store, run, original=None):
    run_id = run["run_id"]
    path = store._root / "work" / run_id
    if paths.inspect_path(path) is None:
        if original is not None and original["directory"] is not None:
            _fail("history_deletion_object_changed")
        if (original is None and run["state"] == "SUCCEEDED"
                and run["execution_kind"] == domain.PROVIDER_KIND):
            _fail("history_deletion_output_unavailable")
        return {"run_id": run_id, "directory": None, "rows": []}
    if run["launch"] is None or run["execution_kind"] != domain.PROVIDER_KIND:
        _fail("history_deletion_ownership_unverified")
    with _folder(store, run_id) as directory:
        verify_workspace_owner(directory, run)
        rows = workspace.inventory(directory)
        if original is None:
            if run["state"] == "SUCCEEDED":
                if proof(directory, run) is None and archive._digest([list(row) for row in rows]) != run["result"]["output_sha256"]:
                    _fail("history_deletion_output_unverified")
        elif original["directory"] != directory.identity:
            _fail("history_deletion_object_changed")
        captured = []
        expected = {row[0]: row for row in original["rows"]} if original is not None else None
        for name, size, digest in rows:
            with _file_parent(directory, name) as (parent, leaf):
                row = [name, size, digest, reclamation._read_bound(parent, leaf, size, digest)]
            if expected is not None and expected.get(name) != row:
                _fail("history_deletion_object_changed")
            captured.append(row)
        return {"run_id": run_id, "directory": directory.identity, "rows": captured}


def _blockers(runs, receipts, lake, entries, state):
    selected_runs, selected_receipts = _ids(entries)
    removed_runs, removed_receipts = archive.deleted_ids(archive._public(state))
    blockers = []

    def block(code, identifier):
        item = {"code": code, "id": identifier}
        if item not in blockers:
            blockers.append(item)

    for run in runs:
        rid = run["run_id"]
        if run["state"] in {"CREATED", "STARTING", "RUNNING", "CANCEL_REQUESTED", "INTERRUPTED"}:
            block("execution_not_terminal", rid)
        if rid in selected_runs or rid in removed_runs:
            continue
        evaluation = run.get("evaluation")
        if evaluation and evaluation.get("source_run_id") in selected_runs:
            block("dependent_evaluation", rid)
        from .training_continuation import continuation_of
        parent = parent_of(run["plan"]) or continuation_of(run["plan"])
        if parent and parent["source_run_id"] in selected_runs:
            block("dependent_training", rid)
    for record in receipts:
        sid = record["submission_id"]
        if sid in selected_receipts or sid in removed_receipts or record["run_id"] in selected_runs:
            continue
        if record["kind"] == "evaluation" and (
                record["intent"].get("source_run_id") in selected_runs
                or record["intent"].get("preparation", {}).get("submission_id") in selected_receipts):
            if record["run_id"] not in removed_runs:
                block("dependent_evaluation_receipt", sid)
        if record["phase"] in {"accepted", "preparing"}:
            if (record["intent"].get("resume_source") or {}).get("source_run_id") in selected_runs:
                block("dependent_training", sid)
            if record.get("retry_of") in selected_runs or record.get("preparation_retry_of") in selected_receipts:
                block("pending_linked_retry", sid)
    for version_id, version in lake["versions"].items():
        # Unregistration withdraws operational protection, not the immutable
        # registry copy or portable evidence. Those are outside this deletion
        # authority; other registered versions and run dependencies still block.
        if version.get("status") == "unregistered":
            continue
        if version["source"]["run_id"] in selected_runs:
            block("registered_checkpoint", version_id)
        for evidence_id, evidence in version["evaluations"].items():
            if evidence["result"]["run_id"] in selected_runs:
                block("registered_evaluation_evidence", evidence_id)
    for event in lake.get("events", ()):
        if event.get("action") == "declare_operational_campaign":
            campaign = event["campaign"]
            preparation = campaign["preparation"]["intent"]["submission_id"]
            if preparation in selected_receipts or any(record["submission_id"] == preparation
                    and record["run_id"] in selected_runs for record in receipts):
                block("reserved_operational_preparation", campaign["id"])
        if event.get("action") == "adopt_operational" and any(
                entry["run"]["run_id"] in selected_runs or entry["receipt"]["submission_id"] in selected_receipts
                for entry in event["history"]):
            block("retained_operational_history", event["report"]["campaign_id"])
        if event.get("action") == "attach_intake_evaluation" and event["run_id"] in selected_runs:
            block("registered_intake_evidence", event["evaluation_id"])
    return sorted(blockers, key=lambda item: (item["code"], item["id"]))


def _publication_plans(project, runs, receipts, lake, entries, state, previous=None):
    """Only reclaim publications referenced exclusively by deleted attempts."""
    selected_runs, selected_receipts = _ids(entries)
    removed_runs, removed_receipts = archive.deleted_ids(archive._public(state))
    excluded_runs = selected_runs | removed_runs
    excluded_receipts = selected_receipts | removed_receipts
    candidate_ids = {(run.get("submission") or {}).get("publication_id")
                     for run in runs if run["run_id"] in selected_runs}
    candidate_ids.update((record.get("preparation") or {}).get("publication_id") or record["publication_id"]
                         for record in receipts if record["submission_id"] in selected_receipts)
    candidate_ids.discard(None)
    retained_runs = [run for run in runs if run["run_id"] not in excluded_runs]
    retained, unknown = _references(
        retained_runs,
        [record for record in receipts if record["submission_id"] not in excluded_receipts
         and record["run_id"] not in excluded_runs], lake)
    # Legacy provider runs without a publication binding cannot prove that
    # a candidate is unreferenced. Keep their possible dependencies intact.
    unknown |= any(run["execution_kind"] == domain.PROVIDER_KIND
                   and run["state"] == "SUCCEEDED"
                   and not (run.get("submission") or {}).get("publication_id")
                   for run in retained_runs)
    eligible = {identifier for identifier in candidate_ids
                if not retained.get(("provider_publication", identifier)) and not unknown}
    prior = {item["id"]: item for item in previous} if previous is not None else None
    if prior is not None:
        if not prior.keys() <= eligible:
            _fail("history_deletion_preview_stale")
        eligible = set(prior)
    if not eligible:
        return []
    destination = project.provider_dataset_destination()
    captured = []
    try:
        with publications._namespace(destination) as parent:
            with ownership.initialization_lock(parent.path, passive=True):
                budget = publications._account(parent, project.scope_id)
                available = publications.MAX_RECLAIMED - budget["reclaimed"]
                present = publications._entries(parent)
                for identifier in sorted(eligible):
                    if identifier not in present:
                        if prior is not None:
                            _fail("history_deletion_object_changed")
                        continue
                    with parent.child(identifier) as directory:
                        _, reservation = publications._record(directory, identifier, project.scope_id)
                        if reservation.get("reclamation") == "reclaimed":
                            if prior is not None:
                                marker = publications.reclamation_marker(directory, identifier, project.scope_id)
                                if marker.decode() != prior[identifier]["marker"]:
                                    _fail("history_deletion_object_changed")
                                captured.append({"id": identifier, "marker": marker.decode(), "rows": []})
                            continue
                        if "owner.json" not in publications._entries(directory):
                            if prior is not None:
                                _fail("history_deletion_object_changed")
                            continue
                        if available <= 0:
                            if prior is not None:
                                _fail("history_deletion_capacity")
                            break
                        marker, rows = reclamation._capture(directory, identifier, project.scope_id)
                        item = {"id": identifier, "marker": marker.decode(),
                                "rows": [list(row) for row in rows]}
                        if prior is not None:
                            old = prior[identifier]
                            expected = {row[0]: row for row in old["rows"]}
                            if item["marker"] != old["marker"] or any(
                                    expected.get(row[0]) != row for row in item["rows"]):
                                _fail("history_deletion_object_changed")
                        captured.append(item)
                        available -= 1
    except FileNotFoundError:
        if prior is not None:
            _fail("history_deletion_object_changed")
        return []
    return captured


def _remove_publications(project, plans):
    if not plans:
        return
    with publications._namespace(project.provider_dataset_destination()) as parent:
        with ownership.initialization_lock(parent.path):
            for plan in plans:
                identifier = plan["id"]
                with parent.child(identifier) as directory:
                    _, reservation = publications._record(directory, identifier, project.scope_id)
                    marker = publications.reclamation_marker(directory, identifier, project.scope_id)
                    if marker.decode() != plan["marker"]:
                        _fail("history_deletion_object_changed")
                    if reservation.get("reclamation") == "reclaimed":
                        if plan["rows"]:
                            _fail("history_deletion_object_changed")
                        continue
                    _, rows = reclamation._capture(directory, identifier, project.scope_id)
                    if [list(row) for row in rows] != plan["rows"]:
                        _fail("history_deletion_preview_stale")
                    try:
                        reclamation._publish_marker(directory, publications.RECLAMATION, marker)
                        for name, size, sha, identity in rows:
                            reclamation._remove_asset(directory, name, size, sha, identity)
                        reclamation._publish_marker(directory, publications.RECLAIMED, marker)
                    except OSError:
                        _fail("history_deletion_interrupted")
                    _, verified = publications._record(directory, identifier, project.scope_id)
                    if verified.get("reclamation") != "reclaimed":
                        _fail("history_deletion_object_changed")


def _proposal(project, store, state, lake, entries, revision):
    entries = _entries(entries)
    if state["revision"] != revision:
        _fail("history_deletion_stale")
    pending = state.get("pending")
    if pending is not None and pending["entries"] != entries:
        _fail("history_deletion_pending")
    if set(map(archive._key, entries)) & set(map(archive._key, state.get("deleted", []))):
        _fail("history_deletion_already_removed")
    archive._validate_attempts(store, entries)
    runs, receipts = _run_state(project, store)
    blocked = _blockers(runs, receipts, lake, entries, state)
    selected, _ = _ids(entries)
    proposal = {"project_scope": project.scope_id, "expected_revision": revision,
                "entries": entries, "blockers": blocked, "reclaimable_bytes": 0,
                "resources": [], "publications": [], "preview_token": None}
    if blocked:
        return proposal, None, [], []
    previous = {plan["run_id"]: plan for plan in pending["workspaces"]} if pending else {}
    remaining = [_capture(store, run, previous.get(run["run_id"]))
                 for run in runs if run["run_id"] in selected]
    remaining.sort(key=lambda plan: plan["run_id"])
    if {plan["run_id"] for plan in remaining} != selected:
        _fail("history_deletion_invalid")
    prepared = _publication_plans(project, runs, receipts, lake, entries, state,
                                  pending.get("publications", []) if pending else None)
    manifest = pending or {"entries": entries, "workspaces": remaining, "publications": prepared}
    validate_pending(manifest)
    for plan in remaining:
        rows = [row for row in plan["rows"] if row[0] != "owner.json"]
        proposal["resources"].append({"run_id": plan["run_id"], "files": len(rows),
            "checkpoint_files": sum(row[0].startswith("artifacts/") and row[0].endswith(".pt") for row in rows),
            "logical_bytes": sum(row[1] for row in rows)})
    proposal["publications"] = [{"publication_id": item["id"], "files": len(item["rows"]),
                                 "logical_bytes": sum(row[1] for row in item["rows"])} for item in prepared]
    proposal["reclaimable_bytes"] = sum(row["logical_bytes"] for row in
                                       (*proposal["resources"], *proposal["publications"]))
    proposal["preview_token"] = archive._digest(["trainer-history-deletion-v2", project.scope_id,
        archive.run_paths._decode_marker(store._marker)["store_id"], revision, lake["revision"],
        manifest, remaining, prepared])
    # Reserve room for the durable authorization before offering a confirm token.
    if len(domain._canonical(manifest)) > archive.MAX_BYTES - (2 << 20):
        _fail("history_deletion_capacity")
    return proposal, manifest, remaining, prepared


def preview(project, *, expected_revision, entries):
    store = TrainingRunStore.open(project=project, inspect_pending=True)
    lake = ModelLake(project)
    with lake._locked() as lake_dir, archive._directory(project) as directory:
        state = archive._read(project, store, directory)
        proposal, _, _, _ = _proposal(project, store, state, lake._read(lake_dir), entries, expected_revision)
        return proposal


def confirm(project, *, expected_revision, entries, preview_token):
    domain._sha(preview_token)
    store = TrainingRunStore.open(project=project, writable=True, inspect_pending=True)
    lake = ModelLake(project)
    with submissions.lease(store), native._prepare_lease(store) as prepared, prepared.acquire(timeout=0):
        with lake._locked(create=True) as lake_dir, archive._directory(project, create=True) as directory:
            state = archive._read(project, store, directory)
            proposal, manifest, remaining, prepared = _proposal(project, store, state, lake._read(lake_dir), entries, expected_revision)
            if manifest is None or proposal["preview_token"] != preview_token:
                _fail("history_deletion_preview_stale")
            if state.get("pending") is None:
                selected = set(map(archive._key, manifest["entries"]))
                state = {**state, "revision": state["revision"] + 1,
                         "entries": [entry for entry in state["entries"] if archive._key(entry) not in selected],
                         "deleted": state.get("deleted", []), "pending": manifest}
                if len(state["entries"]) + len(state["deleted"]) + len(selected) > archive.MAX_ENTRIES:
                    _fail("history_deletion_capacity")
                archive._write(project, store, directory, state)
            # Every subsequent removal is authorized by the persisted manifest.
            for plan in remaining:
                if plan["directory"] is None:
                    continue
                with _folder(store, plan["run_id"]) as folder:
                    if folder.identity != plan["directory"]:
                        _fail("history_deletion_object_changed")
                    for name, size, digest, identity in plan["rows"]:
                        if name != "owner.json":
                            try:
                                with _file_parent(folder, name) as (parent, leaf):
                                    reclamation._remove_asset(parent, leaf, size, digest, identity)
                            except OSError:
                                _fail("history_deletion_interrupted")
                    if {row[0] for row in workspace.inventory(folder)} != {"owner.json"}:
                        _fail("history_deletion_object_changed")
            _remove_publications(project, prepared)
            state = {**state, "revision": state["revision"] + 1,
                     "deleted": sorted([*state["deleted"], *manifest["entries"]], key=archive._key),
                     "pending": None}
            archive._write(project, store, directory, state)
            return {"archive": archive._public(state), "reclaimed_bytes": proposal["reclaimable_bytes"]}

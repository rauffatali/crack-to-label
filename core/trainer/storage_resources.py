"""Project-scoped Trainer inventory and live availability dependencies."""

from collections import defaultdict
import os
import re
import stat

from core.storage import paths

from . import provider_dataset_publication as publications
from . import training_run as domain, training_submission_store as submissions
from .model_lake import ModelLake
from .materialized_snapshot import load_materialized_snapshot
from .training_output_broker import JOURNAL, PUBLISHED_NAMES
from .training_run_store import TrainingRunStore
from . import training_workspace as workspace


_DIGEST = re.compile(r"[a-f0-9]{64}\Z")
_RUN = re.compile(r"[a-f0-9]{32}\Z")
_ACTIVE = {"CREATED", "STARTING", "RUNNING", "CANCEL_REQUESTED"}
_MAX_OBJECTS = 40000
_MAX_RESOURCE_DIRS = 256


class StorageResourceError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _fail(code):
    raise StorageResourceError(code)


def _measurement(path, remaining):
    logical, allocated, files = 0, 0, 0
    pending = [(path, 0)]
    while pending:
        target, depth = pending.pop()
        remaining[0] -= 1
        if remaining[0] < 0 or depth > 5:
            _fail("storage_inventory_limit")
        info = paths.inspect_path(target)
        if info is None:
            _fail("storage_object_changed")
        if stat.S_ISDIR(info.st_mode):
            with os.scandir(target) as children:
                for child in children:
                    if len(pending) >= remaining[0]:
                        _fail("storage_inventory_limit")
                    pending.append((target / child.name, depth + 1))
            after = paths.inspect_path(target)
            if after is None or (after.st_dev, after.st_ino) != (info.st_dev, info.st_ino):
                _fail("storage_object_changed")
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
            logical += info.st_size
            files += 1
        else:
            _fail("storage_object_unsafe")
        blocks = getattr(info, "st_blocks", None)
        if allocated is not None:
            allocated = None if blocks is None else allocated + blocks * 512
    return {"logical_bytes": logical, "allocated_bytes": allocated, "files": files}


def _entries(path):
    info = paths.inspect_path(path)
    if info is None:
        return ()
    if not stat.S_ISDIR(info.st_mode):
        _fail("storage_object_unsafe")
    values = []
    with os.scandir(path) as entries:
        for value in entries:
            if len(values) >= _MAX_RESOURCE_DIRS:
                _fail("storage_inventory_limit")
            values.append(value.name)
    return tuple(sorted(values))


def _run_state(project, store):
    if store is None:
        try:
            store = TrainingRunStore.open(project=project, inspect_pending=True)
        except domain.TrainingRunError as error:
            if error.code == "run_store_not_found":
                return (), ()
            raise
    runs = store.list_runs(limit=_MAX_RESOURCE_DIRS + 1)
    if len(runs) > _MAX_RESOURCE_DIRS:
        _fail("storage_inventory_limit")
    records = []
    after = None
    while True:
        page, after = submissions.list_recent(store, after=after, limit=100)
        records.extend(record for record, _ in page)
        if after is None:
            break
    return tuple(run.to_dict() for run in runs), tuple(records)


def _references(runs, receipts, lake):
    values = defaultdict(list)

    def add(kind, id, source, source_id, reason, live):
        if id:
            values[(kind, id)].append({"kind": source, "id": source_id, "reason": reason, "live": live})

    active_provider = False
    for run in runs:
        run_id = run["run_id"]
        active = run["state"] in _ACTIVE
        retry = run["state"] in {"FAILED", "CANCELLED"} and "evaluation" not in run and "submission" in run
        live = active or retry
        reason = "active_execution" if active else "linked_retry" if retry else "historical_plan"
        publication = (run.get("submission") or {}).get("publication_id")
        if not publication and active and run["execution_kind"] == domain.PROVIDER_KIND:
            active_provider = True
        add("snapshot", run["plan"]["snapshot_id"], "run", run_id, reason, live)
        add("provider_publication", publication, "run", run_id, reason, live)
        evaluation = run.get("evaluation")
        if evaluation:
            selection = evaluation.get("selection") or {}
            add("snapshot", selection.get("snapshot_id"), "run", run_id, reason, active)
            add("workspace", evaluation["source_run_id"], "run", run_id, "evaluation_source", active)
        parent = (run["plan"].get("initialization") or {}).get("version_id")
        add("model_version", parent, "run", run_id, "registered_parent", live)
    for receipt in receipts:
        intent = receipt["intent"]
        live = receipt["phase"] in {"accepted", "preparing"}
        reason = "pending_preparation" if live else "historical_submission"
        prep = receipt.get("preparation") or {}
        add("snapshot", intent.get("snapshot_id"), "submission", receipt["submission_id"], reason, live)
        publication = prep.get("publication_id") or receipt["publication_id"]
        if live and not publication:
            active_provider = True
        add("provider_publication", publication,
            "submission", receipt["submission_id"], reason, live)
        if receipt["kind"] == "retry":
            add("workspace", receipt["retry_of"], "submission", receipt["submission_id"], "linked_retry", live)
        if receipt["kind"] == "evaluation":
            add("workspace", intent.get("source_run_id"), "submission", receipt["submission_id"], "pending_evaluation", live)
            add("snapshot", (intent.get("selection") or {}).get("snapshot_id"),
                "submission", receipt["submission_id"], reason, live)
    for version_id, version in lake["versions"].items():
        source = version["source"]
        add("model_artifact", source["sha256"], "model_version", version_id, "registered_checkpoint_custody", True)
        add("provider_publication", source["publication_id"], "model_version", version_id, "registered_evaluation_dataset", True)
        add("workspace", source["run_id"], "model_version", version_id, "registered_checkpoint_custody", False)
        add("model_version", version["parent"], "model_version", version_id, "registered_child", True)
        for evidence_id, evidence in version["evaluations"].items():
            add("workspace", evidence["result"]["run_id"], "evaluation_evidence", evidence_id, "portable_evidence", False)
    add("model_version", lake["active"], "model_lake", lake["active"], "active_selection", True)
    if baseline := lake["baseline"]:
        add("model_version", baseline["version_id"], "model_lake", baseline["evaluation_id"],
            "scientific_baseline", True)
    for event in lake["events"]:
        previous = event.get("previous_active")
        add("model_version", previous, "model_lake_revision", str(event["revision"]), "rollback_history", True)
    return values, active_provider


def inventory(project, *, store=None, lake_state=None):
    root = project.trainer_root
    scope = project.scope_id
    runs, receipts = _run_state(project, store)
    lake = ModelLake(project).snapshot() if lake_state is None else lake_state
    references, active_provider = _references(runs, receipts, lake)
    budget = [_MAX_OBJECTS]
    items = []

    def add(kind, id, *, path=None, logical=None, reserved=0, state="retained", blockers=(), details=None):
        refs = references.get((kind, id), [])
        blocking = set(blockers) | {edge["reason"] for edge in refs if edge["live"]}
        if logical is None:
            measured = _measurement(path, budget)
        else:
            measured = {"logical_bytes": logical, "allocated_bytes": None, "files": None}
        items.append({"kind": kind, "id": id, "state": state, **measured, "reserved_bytes": reserved,
                      "retained_bytes": measured["logical_bytes"] if state in {"retained", "reclaimed"} else 0,
                      "references": refs, "blocking_reasons": sorted(blocking),
                      "reclaimable": kind in {"provider_publication", "workspace"}
                                     and state in {"retained", "interrupted"} and not blocking,
                      "details": details})

    base = root / "snapshots" / "v1"
    for name in _entries(base):
        if name == ".staging":
            for stage in _entries(base / name):
                add("snapshot_preparation", stage, path=base / name / stage, state="incomplete",
                    blockers=("unverified_preparation_owner",))
        elif _DIGEST.fullmatch(name):
            add("snapshot", name, path=base / name, blockers=("snapshot_reclamation_unavailable",))
        else:
            _fail("storage_object_unsafe")

    provider_root = root / "provider_datasets" / "v1" / "ultralytics"
    if paths.inspect_path(provider_root) is not None:
        with publications._namespace(project.provider_dataset_destination()) as directory:
            for name in _entries(provider_root):
                if name == ".storage.lock":
                    continue
                publications._id(name)
                with directory.child(name) as publication:
                    _, reservation = publications._record(publication, name, scope)
                    known = "owner.json" in publications._entries(publication)
                reclaimed = reservation.get("reclamation")
                add("provider_publication", name, path=provider_root / name,
                    reserved=0 if reclaimed == "reclaimed" else reservation["charge"],
                    state=reclaimed or ("retained" if known else "incomplete"),
                    blockers=("active_publication_identity_unknown",) if known and active_provider else
                             ("unverified_preparation_owner",) if not known else ())

    run_records = {run["run_id"]: run for run in runs}
    registered_runs = {version["source"]["run_id"] for version in lake["versions"].values()}
    for directory, kind in (("data", "execution_workspace"), ("work", "workspace")):
        base = root / "runs" / "v1" / directory
        for id in _entries(base):
            if not _RUN.fullmatch(id):
                _fail("storage_object_unsafe")
            run = run_records.get(id)
            run_state = run["state"] if run else None
            home = base / id
            if run_state in _ACTIVE:
                status, blockers = "active", ("active_execution",)
            elif run_state in ("INTERRUPTED", None):
                status, blockers = "intervention", ("manual_intervention",)
            elif kind == "workspace" and run_state == "SUCCEEDED" and "evaluation" not in run:
                status = _workspace_status(home, run)
                blockers = () if id in registered_runs else ("registered_copy_required",)
            else:
                status, blockers = "retained", ("retained_run_workspace",)
            add(kind, id, path=home, reserved=workspace.MAX_BYTES if kind == "workspace" and status != "reclaimed" else 0,
                state=status, blockers=blockers)
            if kind == "workspace":
                journal = home / "config" / JOURNAL
                if paths.inspect_path(journal) is not None:
                    add("output_broker_journal", id, path=journal, blockers=("verified_run_history",),
                        details={"workspace": id})
                for role in ("checkpoint", "best", "last"):
                    artifact = home / "artifacts" / PUBLISHED_NAMES[role]
                    if paths.inspect_path(artifact) is not None:
                        add("retained_checkpoint", f"{id}:{role}", path=artifact,
                            state=status, blockers=blockers,
                            details={"workspace": id, "role": role})
    for receipt in receipts:
        add("submission", receipt["submission_id"], logical=len(domain._canonical(receipt)),
            state=receipt["phase"], blockers=("durable_operation_identity",))
        if prep := receipt.get("preparation"):
            add("preparation_journal", receipt["submission_id"], logical=len(domain._canonical(prep)),
                state=prep["phase"], blockers=("durable_preparation_evidence",), details=prep)

    owned_models = ModelLake(project)
    for version_id, item in lake["versions"].items():
        source = item["source"]
        add("model_version", version_id, logical=0, blockers=("registered_model_history",),
            details={"status": item["status"], "parent": item["parent"], "checkpoint_sha256": source["sha256"],
                     "active": lake["active"] == version_id})
        for evidence_id, evidence in item["evaluations"].items():
            add("evaluation_evidence", evidence_id, logical=len(domain._canonical(evidence)),
                blockers=("registered_evaluation_history",))
    for name in _entries(owned_models.root):
        if name.endswith(".pt") and _DIGEST.fullmatch(name[:-3]):
            add("model_artifact", name[:-3], path=owned_models.root / name,
                blockers=("registered_or_unverified_custody",))

    return {"project_scope": scope, "items": items,
            "limits": {"provider_reservations": publications.MAX_RESERVATIONS,
                       "provider_bytes": publications.RESEARCH_TOTAL_BYTES - 1,
                       "workspace_bytes": workspace.MAX_BYTES, "workspace_slots": workspace.MAX_WORKSPACES,
                       "project_workspace_bytes": workspace.PROJECT_WORKSPACE_BYTES,
                       "submissions": submissions.MAX_RECORDS,
                       "model_artifact_bytes": lake.get("capacity", {}).get("limit_bytes")}}


def _workspace_status(path, run):
    from . import training_runtime as native
    from .training_workspace_reclamation import MARKERS, proof

    if not any(paths.inspect_path(path / name) is not None for name in MARKERS):
        return "retained"
    with native._pin(path) as directory:
        record = proof(directory, run)
        return record[0] if record is not None else "retained"


def snapshot_details(project, snapshot_id):
    domain._sha(snapshot_id)
    snapshot = load_materialized_snapshot(project.trainer_root, snapshot_id)
    return {"project_scope": project.scope_id, "snapshot_id": snapshot_id,
            "class_map": [item.to_dict() for item in snapshot.spec.class_map],
            "members": [{"stable_image_id": member.stable_image_id, "normalized_rel_path": member.normalized_source_path,
                         "annotation_count": member.annotation_count, "approval_state": member.approval_state}
                        for member in snapshot.manifest.members]}

"""Project-scoped Trainer inventory and live availability dependencies."""

from collections import defaultdict
import os
import re
import shutil
import stat

from core.storage import paths

from . import provider_dataset_publication as publications
from . import training_run as domain, training_submission_store as submissions
from .model_lake import ModelLake, empty_snapshot
from .materialized_snapshot import load_materialized_snapshot
from .training_output_broker import JOURNAL, PUBLISHED_NAMES
from .training_run_store import TrainingRunStore
from . import storage_dataset_catalog as catalog
from . import training_workspace as workspace, training_runtime as native


_DIGEST = re.compile(r"[a-f0-9]{64}\Z")
_RUN = re.compile(r"[a-f0-9]{32}\Z")
_ACTIVE = {"CREATED", "STARTING", "RUNNING", "CANCEL_REQUESTED"}
_MAX_OBJECTS = 40000
_MAX_RESOURCE_DIRS = 512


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
        if not publication and (active or run["state"] == "SUCCEEDED") and run["execution_kind"] == domain.PROVIDER_KIND:
            active_provider = True
        add("snapshot", run["plan"]["snapshot_id"], "run", run_id, reason if live else "retained_run_snapshot", True)
        # A retained successful run still needs its exact publication for
        # validation/evaluation and registration, regardless of registration.
        add("provider_publication", publication, "run", run_id,
            "retained_evaluation_dataset" if run["state"] == "SUCCEEDED" else reason,
            live or run["state"] == "SUCCEEDED")
        evaluation = run.get("evaluation")
        if evaluation:
            selection = evaluation.get("selection") or {}
            add("snapshot", selection.get("snapshot_id"), "run", run_id, "retained_evaluation_snapshot", True)
            add("provider_publication", evaluation.get("source_publication_id"), "run", run_id,
                "retained_evaluation_source_dataset", live or run["state"] == "SUCCEEDED")
            add("workspace", evaluation.get("source_run_id"), "run", run_id, "evaluation_source", active)
        parent = (run["plan"].get("initialization") or {}).get("version_id")
        add("model_version", parent, "run", run_id, "registered_parent", live)
        from .training_continuation import continuation_of
        if continuation := continuation_of(run["plan"]):
            add("workspace", continuation["source_run_id"], "run", run_id, "continuation_source", True)
    for receipt in receipts:
        intent = receipt["intent"]
        live = receipt["phase"] in {"accepted", "preparing"}
        reason = "pending_preparation" if live else "historical_submission"
        prep = receipt.get("preparation") or {}
        add("snapshot", intent.get("preparation", intent).get("snapshot_id"), "submission", receipt["submission_id"],
            reason if live else "retained_submission_snapshot", True)
        publication = prep.get("publication_id") or receipt["publication_id"]
        if live and not publication:
            active_provider = True
        add("provider_publication", publication,
            "submission", receipt["submission_id"], reason, live)
        if continuation := intent.get("resume_source"):
            add("workspace", continuation["source_run_id"], "submission", receipt["submission_id"], "continuation_source", live)
        if receipt["kind"] == "retry":
            add("workspace", receipt["retry_of"], "submission", receipt["submission_id"], "linked_retry", live)
        if receipt["kind"] == "evaluation":
            add("workspace", intent.get("source_run_id"), "submission", receipt["submission_id"], "pending_evaluation", live)
            add("snapshot", intent.get("snapshot_id") or (intent.get("selection") or {}).get("snapshot_id"),
                "submission", receipt["submission_id"], reason if live else "retained_submission_snapshot", True)
    for version_id, version in lake["versions"].items():
        source = version["source"]
        add("model_artifact", source["sha256"], "model_version", version_id, "registered_checkpoint_custody", True)
        registered = version.get("status") != "unregistered"
        add("provider_publication", source["publication_id"], "model_version", version_id, "registered_evaluation_dataset", registered)
        add("snapshot", (source.get("plan") or {}).get("snapshot_id"), "model_version", version_id,
            "registered_model_snapshot", registered)
        add("workspace", source["run_id"], "model_version", version_id, "registered_checkpoint_custody", False)
        add("model_version", version["parent"], "model_version", version_id, "registered_child", True)
        for evidence_id, evidence in version["evaluations"].items():
            result = evidence["result"]
            add("workspace", result["run_id"], "evaluation_evidence", evidence_id, "portable_evidence", False)
            add("snapshot", (result.get("provenance") or {}).get("snapshot_id"), "model_version", version_id,
                "registered_model_snapshot", registered)
            add("snapshot", ((result.get("evaluation") or {}).get("selection") or {}).get("snapshot_id"),
                "model_version", version_id, "registered_model_snapshot", registered)
    add("model_version", lake["active"], "model_lake", lake["active"], "active_selection", True)
    if baseline := lake["baseline"]:
        add("model_version", baseline["version_id"], "model_lake", baseline["evaluation_id"],
            "scientific_baseline", True)
    for event in lake["events"]:
        if event.get("action") == "human_loop_prepare":
            for identifier in (event["snapshot_id"], *(item["snapshot_id"] for item in event["tests"])):
                add("snapshot", identifier, "human_loop", event["cycle_id"], "retained_cycle_snapshot", True)
        if event.get("action") == "declare_operational_campaign":
            campaign = event["campaign"]
            for field in ("population_snapshot_id","training_snapshot_id","test_snapshot_id"):
                add("snapshot", campaign["partition"][field], "operational_campaign", campaign["id"],
                    "reserved_operational_population", True)
            add("provider_publication", campaign["preparation"]["publication_id"],
                "operational_campaign", campaign["id"], "reserved_operational_preparation", True)
            add("model_artifact", campaign["anchor"]["sha256"], "operational_campaign", campaign["id"],
                "original_rollback_anchor", True)
        if event.get("action") == "attach_intake_evaluation":
            result = event["entry"]["result"]
            evidence_id = event["evaluation_id"]
            intent = result["evaluation"]
            add("workspace", result["run_id"], "evaluation_evidence", evidence_id, "portable_evidence", False)
            add("snapshot", result["provenance"]["snapshot_id"], "evaluation_evidence", evidence_id,
                "retained_intake_source_snapshot", True)
            add("snapshot", (intent.get("selection") or {}).get("snapshot_id"), "evaluation_evidence",
                evidence_id, "retained_intake_evaluation_snapshot", True)
            add("provider_publication", intent.get("source_publication_id"), "evaluation_evidence",
                evidence_id, "retained_intake_source_dataset", True)
            add("provider_publication", result["provenance"]["publication_id"], "evaluation_evidence",
                evidence_id, "retained_intake_evaluation_dataset", True)
        previous = event.get("previous_active")
        add("model_version", previous, "model_lake_revision", str(event["revision"]), "rollback_history", True)
    return values, active_provider


def inventory(project, *, store=None, lake_state=None):
    root = project.trainer_root
    scope = project.scope_id
    runs, receipts = _run_state(project, store)
    from .training_history_archive import snapshot, deleted_ids, HistoryArchiveError

    try:
        history = snapshot(project, store=store)
    except HistoryArchiveError:
        _fail("storage_object_changed")
    deleted, deleted_receipts = deleted_ids({"deleted": history.get("deleted", [])})
    pending, _ = deleted_ids({"deleted": history.get("pending_deletion", [])})
    lake = ModelLake(project).snapshot() if lake_state is None else lake_state
    references, active_provider = _references(
        [run for run in runs if run["run_id"] not in deleted],
        [record for record in receipts if record["submission_id"] not in deleted_receipts], lake)
    labels = catalog.DatasetCatalog(runs, receipts, lake)
    budget = [_MAX_OBJECTS]
    items = []

    def add(kind, id, *, path=None, logical=None, reserved=0, state="retained", blockers=(), details=None):
        refs = labels.references(references.get((kind, id), []))
        blocking = set(blockers) | {edge["reason"] for edge in refs if edge["live"]}
        if logical is None:
            measured = _measurement(path, budget)
        else:
            measured = {"logical_bytes": logical, "allocated_bytes": None, "files": None}
        items.append({"kind": kind, "id": id, "state": state, **measured, "reserved_bytes": reserved,
                      "retained_bytes": measured["logical_bytes"] if state in {"retained", "reclaimed"} else 0,
                      "references": refs, "blocking_reasons": sorted(blocking),
                      "reclaimable": kind in {"snapshot", "provider_publication", "workspace"}
                                     and state in {"retained", "interrupted"} and not blocking,
                      "details": details or labels.describe("run" if kind in ("workspace","execution_workspace") else kind, id)})

    base = root / "snapshots" / "v1"
    composition_dependencies = {}
    for name in _entries(base):
        if name == ".staging":
            for stage in _entries(base / name):
                add("snapshot_preparation", stage, path=base / name / stage, state="incomplete",
                    blockers=("unverified_preparation_owner",))
        elif _DIGEST.fullmatch(name):
            from .snapshot_reclamation import describe
            try:
                status, spec, receipt = describe(base / name, name, scope)
                details = labels.snapshot(name, spec)
                if receipt:
                    details["composition_kind"] = receipt["kind"]
                    if status != "reclaimed" and receipt["kind"] == "adaptation":
                        composition_dependencies[name] = [test["snapshot_id"] for test in receipt["independent_tests"]]
                blockers = ()
            except (ValueError, OSError, TypeError, KeyError, AttributeError, OverflowError):
                details = {"name": "Frozen dataset", "metadata_unavailable": True}
                status, blockers = "intervention", ("snapshot_metadata_unverified",)
            add("snapshot", name, path=base / name, state=status, blockers=blockers, details=details)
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
                    size, reservation = publications._record(publication, name, scope)
                    known = "owner.json" in publications._entries(publication)
                    try:
                        metadata = catalog.publication_metadata(publication, name, scope) if known else {}
                    except (ValueError, OSError, TypeError, KeyError, AttributeError, OverflowError):
                        metadata = {"metadata_unavailable": True}
                    details = labels.publication(name, metadata)
                reclaimed = reservation.get("reclamation")
                add("provider_publication", name, path=provider_root / name,
                    reserved=0 if reclaimed == "reclaimed" else
                        (size if known and not reclaimed and reservation["charge"] == publications.LOCAL_DATA_BYTES
                         else reservation.get("reserved_bytes", reservation["charge"])),
                    state=reclaimed or ("retained" if known else "incomplete"),
                    blockers=("active_publication_identity_unknown",) if known and active_provider else
                             ("unverified_preparation_owner",) if not known else (), details=details)

    # A snapshot is protected independently of the run history by frozen
    # partitions and generated publications. Unknown legacy dependencies fail closed.
    counts = defaultdict(int)
    unknown_publications = False
    for item in items:
        if item["kind"] != "provider_publication" or item["state"] == "reclaimed":
            continue
        detail = item.get("details") or {}
        identifier = detail.get("snapshot_id")
        if not identifier:
            unknown_publications = True
            continue
        if item["state"] == "retained":
            counts[identifier] += 1
        for bound in {identifier, detail.get("source_snapshot_id")} - {None}:
            references[("snapshot",bound)].append({
                "kind":"provider_publication", "id":item["id"], "reason":"retained_prepared_dataset",
                "live":True, "name":detail.get("name") or "Prepared dataset"})
    for composition, tests in composition_dependencies.items():
        for identifier in tests:
            references[("snapshot", identifier)].append({
                "kind": "snapshot", "id": composition, "reason": "composition_independent_test",
                "live": True, "name": "Adaptation composition",
            })
    unknown_partitions = False
    if any(item["kind"] == "snapshot" for item in items):
        from . import partition_store
        try:
            for plan in partition_store.list_plans(project):
                for field in ("population_snapshot_id","training_snapshot_id","test_snapshot_id"):
                    references[("snapshot",plan[field])].append({
                        "kind":"partition", "id":plan["partition_id"], "reason":"frozen_partition_snapshot",
                        "live":True, "name":"Frozen partition ("+field.removesuffix("_snapshot_id")+")"})
        except (ValueError, OSError, TypeError, KeyError, AttributeError, OverflowError):
            unknown_partitions = True
    for item in items:
        if item["kind"] != "snapshot":
            continue
        item["details"]["prepared_publications"] = counts[item["id"]]
        item["references"] = labels.references(references[("snapshot",item["id"])])
        blockers = set(item["blocking_reasons"]) | {ref["reason"] for ref in item["references"] if ref["live"]}
        if unknown_publications:
            blockers.add("snapshot_publication_dependency_unverified")
        if unknown_partitions:
            blockers.add("snapshot_partition_dependency_unverified")
        item["blocking_reasons"] = sorted(blockers)
        item["reclaimable"] = item["state"] in {"retained","interrupted"} and not blockers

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
            if id in deleted:
                status, blockers = "deleted", ("durable_operation_identity",)
            elif id in pending:
                status, blockers = "deletion_pending", ("manual_intervention",)
            elif run_state in _ACTIVE:
                status, blockers = "active", ("active_execution",)
            elif run_state in ("INTERRUPTED", None):
                status, blockers = "intervention", ("manual_intervention",)
            elif kind == "workspace" and run_state == "SUCCEEDED" and "evaluation" not in run:
                status = _workspace_status(home, run)
                blockers = () if id in registered_runs else ("registered_copy_required",)
            else:
                status, blockers = "retained", ("retained_run_workspace",)
            reserved=0
            if kind=="workspace" and status not in {"reclaimed", "deleted"}:
                with native._pin(home) as pinned:
                    reserved=workspace.workspace_limits(pinned)[0]
            add(kind, id, path=home, reserved=reserved,
                state=status, blockers=blockers)
            if kind == "workspace":
                journal = home / "config" / JOURNAL
                if paths.inspect_path(journal) is not None:
                    add("output_broker_journal", id, path=journal, blockers=("verified_run_history",),
                        details={"workspace": id})
                for role in ("checkpoint", "best", "last", "resume"):
                    artifact = home / "artifacts" / PUBLISHED_NAMES[role]
                    if paths.inspect_path(artifact) is not None:
                        add("retained_checkpoint", f"{id}:{role}", path=artifact,
                            state=status, blockers=blockers,
                            details={"workspace": id, "role": role})
    for receipt in receipts:
        add("submission", receipt["submission_id"], logical=len(domain._canonical(receipt)),
            state="deleted" if receipt["submission_id"] in deleted_receipts else receipt["phase"],
            blockers=("durable_operation_identity",))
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
        digest, _, suffix = name.rpartition(".")
        if suffix in {"pt", "safetensors"} and _DIGEST.fullmatch(digest):
            add("model_artifact", digest, path=owned_models.root / name,
                blockers=("registered_or_unverified_custody",))

    return _inventory_response(scope, items, root, lake.get("capacity", {}).get("limit_bytes"))


def empty_inventory(scope, root):
    """Report first-use capacity without creating a project or Trainer directory."""
    return _inventory_response(scope, [], root, empty_snapshot(scope)["capacity"]["limit_bytes"])


def _inventory_response(scope, items, root, model_artifact_limit):
    # An empty project's eventual destination can be absent. Measure the
    # existing, verified ancestor on the intended storage volume, not cwd.
    capacity_root = paths.canonical_directory(root, must_exist=False)
    while paths.inspect_path(capacity_root) is None:
        capacity_root = capacity_root.parent
    paths.directory_identity(capacity_root)
    return {"project_scope": scope, "items": items,
            "limits": {"local_dynamic_capacity": True,
                       "local_available_bytes": max(0, shutil.disk_usage(capacity_root).free - publications.LOCAL_DISK_HEADROOM),
                       "local_publication_count_limit": publications.MAX_LOCAL_RESERVATIONS,
                       "local_workspace_count_limit": workspace.MAX_LOCAL_WORKSPACES,
                       "local_publication_bytes": publications.LOCAL_DATA_BYTES,
                       "provider_reservations": publications.MAX_RESERVATIONS,
                       "provider_bytes": publications.LOCAL_TOTAL_BYTES - 1,
                       "workspace_bytes": workspace.LOCAL_WORKSPACE_BYTES, "workspace_slots": workspace.MAX_WORKSPACES,
                       "project_workspace_bytes": workspace.LOCAL_PROJECT_BYTES,
                       "submissions": submissions.MAX_RECORDS,
                       "model_artifact_bytes": model_artifact_limit}}


def _workspace_status(path, run):
    from . import training_runtime as native
    from .training_workspace_reclamation import MARKERS, proof

    if not any(paths.inspect_path(path / name) is not None for name in MARKERS):
        return "retained"
    with native._pin(path) as directory:
        record = proof(directory, run)
        return record[0] if record is not None else "retained"


def snapshot_details(project, snapshot_id):
    from .composition_snapshot import read_receipt

    domain._sha(snapshot_id)
    snapshot = load_materialized_snapshot(project.trainer_root, snapshot_id)
    runs, receipts = _run_state(project, None)
    labels = catalog.DatasetCatalog(runs, receipts, {"versions": {}})
    receipt = read_receipt(snapshot)
    return {"project_scope": project.scope_id, "snapshot_id": snapshot_id,
            **({"composition": receipt} if receipt else {}),
            "summary": snapshot.spec.summary.to_dict(),
            "details": labels.snapshot(snapshot_id, snapshot.spec),
            "previous_splits": labels.previous_splits(snapshot_id, snapshot.spec),
            "class_map": [item.to_dict() for item in snapshot.spec.class_map],
            "members": [{"stable_image_id": member.stable_image_id, "normalized_rel_path": member.normalized_source_path,
                         "annotation_count": member.annotation_count, "approval_state": member.approval_state}
                        for member in snapshot.manifest.members]}

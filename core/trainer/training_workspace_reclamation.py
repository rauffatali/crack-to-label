"""Reclaim redundant run inputs and checkpoints while retaining verified results."""

from contextlib import ExitStack, contextmanager
import hashlib

from . import training_run as domain, training_runtime as native, training_workspace as workspace
from . import training_submission_store as submissions
from .storage_resources import StorageResourceError


STARTED = ".cleanup.json"
COMPLETE = ".cleanup-complete.json"
PENDING = ".cleanup.pending"
MARKERS = frozenset((STARTED, COMPLETE, PENDING))
MAX_MARKER_BYTES = workspace.LOCAL_METADATA_BYTES
MAX_RECLAIMED = 128


def _fail(code):
    raise StorageResourceError(code)


def _redundant(name, *, preserve_weights=False, evaluation=False):
    if preserve_weights:
        # Evaluation input pixels/labels are part of scientific result
        # verification. Training results use retained metrics and checkpoint
        # commitments; only their redundant input copies may be removed.
        return name.startswith("cache/") or (not evaluation and name.startswith("inputs/"))
    return name.startswith("inputs/") or name in {
        "artifacts/checkpoint.pt", "artifacts/best.pt", "artifacts/last.pt",
    }


def _digest(rows):
    return hashlib.sha256(domain._canonical([list(row) for row in rows])).hexdigest()


def _binding(directory, run, *, preserve_weights=False):
    if (run["state"] != "SUCCEEDED" or (not preserve_weights and "evaluation" in run)
            or run["execution_kind"] != domain.PROVIDER_KIND):
        _fail("reclamation_unavailable")
    return {"schema_version": 2 if preserve_weights else 1, "scope_id": run["scope_id"], "store_id": run["store_id"],
            "run_id": run["run_id"], "revision": run["revision"], "directory": directory.identity,
            "output_sha256": run["result"]["output_sha256"]}


def _validate_rows(rows, *, limits=(workspace.MAX_BYTES,workspace.MAX_FILES,workspace.MAX_OBJECTS)):
    byte_limit,file_limit,_=limits
    if type(rows) is not list or not 1 <= len(rows) <= file_limit:
        _fail("reclamation_object_changed")
    values = {}
    for row in rows:
        if type(row) is not list or len(row) != 3:
            _fail("reclamation_object_changed")
        name, size, digest = row
        if (type(name) is not str or name in values or name in MARKERS
                or not all(workspace._LEAF.fullmatch(part) and part not in (".", "..") for part in name.split("/"))):
            _fail("reclamation_object_changed")
        domain._integer(size, 0, byte_limit)
        domain._sha(digest)
        values[name] = (name, size, digest)
    if sum(size for _, size, _ in values.values()) > byte_limit:
        _fail("reclamation_object_changed")
    return values


def preserves_weights(encoded):
    # Used only after proof() has validated the full marker and output digest.
    return domain._decode(encoded, limit=MAX_MARKER_BYTES, depth=6)["schema_version"] == 2


def proof_metadata(directory, run):
    """Verify marker and original output commitment without claiming custody."""
    markers = workspace._names(directory) & MARKERS
    if not markers:
        return None
    if COMPLETE in markers and markers != {COMPLETE, STARTED}:
        _fail("reclamation_object_changed")
    encoded = workspace._read(directory, STARTED if STARTED in markers else PENDING, MAX_MARKER_BYTES)
    if any(workspace._read(directory, name, MAX_MARKER_BYTES) != encoded for name in markers):
        _fail("reclamation_object_changed")
    wire = domain._decode(encoded, limit=MAX_MARKER_BYTES, depth=6)
    preserve_weights = wire.get("schema_version") == 2
    binding = _binding(directory, run, preserve_weights=preserve_weights)
    domain._fields(wire, (*binding, "rows"))
    if domain._canonical(wire) != encoded or any(wire[key] != value for key, value in binding.items()):
        _fail("reclamation_object_changed")
    expected = _validate_rows(wire["rows"],limits=workspace.workspace_limits(directory))
    if _digest(expected.values()) != binding["output_sha256"]:
        _fail("reclamation_object_changed")
    return ("reclaimed" if COMPLETE in markers else "interrupted", encoded, tuple(expected.values()))


def proof(directory, run):
    metadata = proof_metadata(directory, run)
    if metadata is None:
        return None
    state, encoded, original = metadata
    preserve_weights = preserves_weights(encoded)
    expected = {row[0]: row for row in original}
    rows = workspace.inventory(directory, exclude=MARKERS)
    actual = {name: (name, size, digest) for name, size, digest in rows}
    if any(expected.get(name) != item for name, item in actual.items()):
        _fail("reclamation_object_changed")
    missing = expected.keys() - actual.keys()
    evaluation = "evaluation" in run
    if (any(not _redundant(name, preserve_weights=preserve_weights, evaluation=evaluation) for name in missing)
            or state == "reclaimed" and any(_redundant(name, preserve_weights=preserve_weights, evaluation=evaluation) for name in actual)):
        _fail("reclamation_object_changed")
    return (state, encoded, rows, original)


@contextmanager
def _folder(store, run_id):
    with native._pin(store._root) as root, root.child("work") as work, work.child(run_id) as directory:
        yield directory


@contextmanager
def _file_parent(directory, relative):
    *parents, leaf = relative.split("/")
    with ExitStack() as stack:
        for name in parents:
            directory = stack.enter_context(directory.child(name))
        yield directory, leaf


def _capture(directory, run, *, preserve_weights=False):
    from .storage_reclamation import _read_bound
    from .training_verified_output import verify_workspace_owner

    verify_workspace_owner(directory, run)
    existing = proof(directory, run)
    if existing is None:
        rows = workspace.inventory(directory)
        binding = _binding(directory, run, preserve_weights=preserve_weights)
        if _digest(rows) != binding["output_sha256"]:
            _fail("reclamation_object_changed")
        encoded = domain._canonical({**binding, "rows": [list(row) for row in rows]})
        if len(encoded) > MAX_MARKER_BYTES:
            _fail("reclamation_metadata_capacity")
    else:
        state, encoded, rows, _ = existing
        if state != "interrupted" or preserves_weights(encoded) != preserve_weights:
            _fail("reclamation_unavailable")
    pending = []
    for name, size, digest in rows:
        if _redundant(name, preserve_weights=preserve_weights, evaluation="evaluation" in run):
            with _file_parent(directory, name) as (parent, leaf):
                pending.append((name, size, digest, _read_bound(parent, leaf, size, digest)))
    return encoded, pending


def _proposal(project, store, run, lake_state):
    from .storage_resources import inventory

    run_id = run["run_id"]
    resource = next((item for item in inventory(project, store=store, lake_state=lake_state)["items"]
                     if (item["kind"], item["id"]) == ("workspace", run_id)), None)
    if resource is None:
        _fail("reclamation_unavailable")
    proposal = {"project_scope": project.scope_id, "resource_id": run_id, "kind": "workspace",
                "state": resource["state"], "blocking_reasons": resource["blocking_reasons"],
                "references": resource["references"], "preview_token": None, "reclaimable_bytes": 0}
    if not proposal["blocking_reasons"] and proposal["state"] in ("retained", "interrupted"):
        with _folder(store, run_id) as directory:
            encoded, pending = _capture(directory, run)
        proposal["preview_token"] = _token(proposal, encoded, pending)
        proposal["reclaimable_bytes"] = sum(size for _, size, _, _ in pending)
    return proposal


def _token(proposal, encoded, pending):
    return hashlib.sha256(domain._canonical(["trainer-workspace-cleanup-v1", encoded.decode(),
        proposal["state"], proposal["references"], pending])).hexdigest()


def preview(project, run_id):
    from .model_lake import ModelLake
    from .training_run_store import TrainingRunStore

    domain._uuid(run_id)
    store = TrainingRunStore.open(project=project, inspect_pending=True)
    return _proposal(project, store, store.get(run_id).to_dict(), ModelLake(project).snapshot())


def confirm(project, run_id, preview_token):
    from .model_lake import ModelLake, _artifact_name, _inspect_artifact
    from .storage_reclamation import _publish_marker, _remove_asset
    from .training_run_store import TrainingRunStore

    domain._uuid(run_id)
    domain._sha(preview_token)
    store = TrainingRunStore.open(project=project, writable=True, inspect_pending=True)
    lake = ModelLake(project)
    with submissions.lease(store), lake._locked() as lake_dir:
        run = store.get(run_id).to_dict()
        state = lake._read(lake_dir)
        proposal = _proposal(project, store, run, state)
        if proposal["preview_token"] != preview_token:
            _fail("reclamation_preview_stale")
        retained = [item["source"] for item in state["versions"].values()
                    if item["source"]["run_id"] == run_id]
        if not retained:
            _fail("reclamation_unavailable")
        for source in retained:
            if source["output_sha256"] != run["result"]["output_sha256"]:
                _fail("reclamation_object_changed")
            _inspect_artifact(lake_dir, _artifact_name(source), source)
        with _folder(store, run_id) as directory:
            encoded, pending = _capture(directory, run)
            if _token(proposal, encoded, pending) != preview_token:
                _fail("reclamation_preview_stale")
            _publish_marker(directory, STARTED, encoded, pending=PENDING)
            try:
                for name, size, digest, identity in pending:
                    with _file_parent(directory, name) as (parent, leaf):
                        _remove_asset(parent, leaf, size, digest, identity)
                _publish_marker(directory, COMPLETE, encoded, pending=PENDING)
            except OSError:
                _fail("reclamation_interrupted")
            if proof(directory, run)[0] != "reclaimed":
                _fail("reclamation_object_changed")
    return {"project_scope": project.scope_id, "resource_id": run_id, "kind": "workspace",
            "state": "reclaimed", "reclaimed_bytes": proposal["reclaimable_bytes"]}

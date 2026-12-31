"""Explicit reclamation of unreferenced, project-owned frozen snapshot payloads.

The manifest/spec and durable reclamation markers survive. No original
project files or unrelated resources are within this deletion authority.
"""
from contextlib import ExitStack

from core.storage import ownership, paths
from . import materialized_snapshot as sealed, materialization
from . import provider_dataset_publication as publications
from . import training_run as domain, training_runtime as native
from . import training_submission_store as submissions
from .model_lake import ModelLake
from .paths import snapshot_base, snapshot_publication_lock
from .storage_dataset_catalog import read_snapshot_metadata
from .training_run_store import TrainingRunStore


STARTED, COMPLETE, PENDING = sealed.SNAPSHOT_RECLAMATION_MARKERS
MARKERS = {STARTED, COMPLETE, PENDING}


def _fail(code):
    from .storage_resources import StorageResourceError
    raise StorageResourceError(code)


def _metadata(directory, identifier, scope):
    manifest, spec, encoded = read_snapshot_metadata(directory, identifier)
    present = publications._entries(directory)
    markers = present & MARKERS
    expected = {"manifest.json", "spec.json", "m"}
    if any(row.relative_path == "composition.json" for row in manifest.files):
        from .composition_snapshot import read_receipt
        read_receipt(sealed.MaterializedSnapshot(directory.path, manifest, spec))
        expected.add("composition.json")
    if present - MARKERS != expected:
        _fail("reclamation_object_changed")
    marker = domain._canonical({"schema_version": 1, "scope_id": scope,
        "snapshot_id": identifier, "manifest_sha256": sealed.sha256(encoded),
        "directory": directory.identity})
    if any(publications.read_file(directory, name, limit=8192) != marker for name in markers):
        _fail("reclamation_object_changed")
    if COMPLETE in markers and markers != {STARTED, COMPLETE}:
        _fail("reclamation_object_changed")
    state = "reclaimed" if COMPLETE in markers else "interrupted" if markers else "retained"
    return state, marker, manifest, spec


def describe(path, identifier, scope):
    with native._pin(path) as directory:
        state, _, manifest, spec = _metadata(directory, identifier, scope)
        from .composition_snapshot import read_receipt
        return state, spec, read_receipt(sealed.MaterializedSnapshot(path, manifest, spec))


def _capture(directory, identifier, scope):
    from .storage_reclamation import _read_bound

    state, marker, manifest, spec = _metadata(directory, identifier, scope)
    if state == "reclaimed":
        _fail("reclamation_unavailable")
    present = publications._entries(directory)
    # The original full scientific and semantic verification is mandatory
    # before authorization is recorded. A restart uses that durable binding.
    if STARTED not in present and PENDING not in present:
        sealed.verify_snapshot_directory(directory.path, identifier)
    descriptors = {row.relative_path: row for row in manifest.files}
    expected = {"spec.json"} | ({"composition.json"} if "composition.json" in descriptors else set())
    for member, selected in zip(manifest.members, spec.members):
        prefix = "m/" + selected.stable_image_id
        if (member.stable_image_id != selected.stable_image_id
                or member.image_path != prefix + "/image.bin"
                or member.annotation_path != prefix + "/annotation.json"):
            _fail("reclamation_object_changed")
        expected.update((member.image_path, member.annotation_path))
    if len(manifest.members) != len(spec.members) or set(descriptors) != expected:
        _fail("reclamation_object_changed")
    remaining = []
    with directory.child("m") as members:
        if publications._entries(members) != {member.stable_image_id for member in spec.members}:
            _fail("reclamation_object_changed")
        for member in manifest.members:
            with members.child(member.stable_image_id) as leaf:
                names = publications._entries(leaf)
                if (not names <= {"image.bin", "annotation.json"}
                        or STARTED not in present and names != {"image.bin", "annotation.json"}):
                    _fail("reclamation_object_changed")
                for name in sorted(names):
                    relative = "m/" + member.stable_image_id + "/" + name
                    fact = descriptors[relative]
                    identity = _read_bound(leaf, name, fact.byte_size, fact.sha256)
                    remaining.append((relative, fact.byte_size, fact.sha256, identity))
    return state, marker, remaining


def _token(state, marker, references, remaining):
    return sealed.sha256(domain._canonical([
        "trainer-snapshot-reclamation-v1", marker.decode("ascii"), state, references, remaining]))


def _preview(project, identifier, *, store=None, lake_state=None):
    from .storage_resources import inventory

    domain._sha(identifier)
    resource = next((item for item in inventory(project, store=store, lake_state=lake_state)["items"]
                     if item["kind"] == "snapshot" and item["id"] == identifier), None)
    if resource is None:
        _fail("reclamation_unavailable")
    blockers = resource["blocking_reasons"]
    token = None
    size = 0
    if not blockers and resource["state"] in ("retained", "interrupted"):
        with native._pin(snapshot_base(project.trainer_root) / identifier) as directory:
            state, marker, remaining = _capture(directory, identifier, project.scope_id)
        if state != resource["state"]:
            _fail("reclamation_object_changed")
        token = _token(state, marker, resource["references"], remaining)
        size = sum(row[1] for row in remaining)
    return {"project_scope": project.scope_id, "kind": "snapshot", "resource_id": identifier,
            "state": resource["state"], "preview_token": token, "reclaimable_bytes": size,
            "blocking_reasons": blockers, "references": resource["references"]}


def preview(project, identifier):
    return _preview(project, identifier)


def confirm(project, identifier, preview_token):
    from . import storage_reclamation as cleanup
    from .training_workspace_reclamation import _file_parent

    domain._sha(identifier)
    domain._sha(preview_token)
    root = project.trainer_root
    # Initialize only on an explicit confirmation, not when browsing or
    # previewing an orphan snapshot. Serialize with admission and partition
    # publication before checking dependencies again.
    try:
        store = TrainingRunStore.open(project=project, writable=True, inspect_pending=True)
    except domain.TrainingRunError as error:
        if error.code != "run_store_not_found":
            raise
        store = TrainingRunStore.initialize(project=project)
    lake = ModelLake(project)
    with submissions.lease(store), lake._locked(create=True) as lake_dir, \
            materialization._root_lock(root), snapshot_publication_lock(root), ExitStack() as locks:
        provider_root = root / "provider_datasets" / "v1" / "ultralytics"
        if paths.inspect_path(provider_root) is not None:
            locks.enter_context(ownership.initialization_lock(provider_root))
        previous = _preview(project, identifier, store=store, lake_state=lake._read(lake_dir))
        if previous["preview_token"] != preview_token:
            _fail("reclamation_preview_stale")
        with native._pin(snapshot_base(root) / identifier) as directory:
            state, marker, remaining = _capture(directory, identifier, project.scope_id)
            if _token(state, marker, previous["references"], remaining) != preview_token:
                _fail("reclamation_preview_stale")
            # A published marker makes the snapshot unavailable to all
            # existing sealed readers before removing any member bytes.
            cleanup._publish_marker(directory, STARTED, marker, pending=PENDING)
            try:
                for relative, size, digest, identity in remaining:
                    with _file_parent(directory, relative) as (parent, name):
                        cleanup._remove_asset(parent, name, size, digest, identity)
                # Recheck the exact remaining member inventory before completing.
                _, _, residual = _capture(directory, identifier, project.scope_id)
                if residual:
                    _fail("reclamation_object_changed")
                cleanup._publish_marker(directory, COMPLETE, marker, pending=PENDING)
            except OSError:
                _fail("reclamation_interrupted")
            if _metadata(directory, identifier, project.scope_id)[0] != "reclaimed":
                _fail("reclamation_object_changed")
    return {"project_scope": project.scope_id, "kind": "snapshot", "resource_id": identifier,
            "state": "reclaimed", "reclaimed_bytes": previous["reclaimable_bytes"]}

"""Explicit, restartable reclamation of verified project provider publications."""

import hashlib
import json
import os

from core.storage import ownership

from . import provider_dataset_publication as publications
from . import training_run as domain, training_runtime as native, training_submission_store as submissions
from .model_lake import ModelLake
from .storage_resources import StorageResourceError, inventory
from .training_run_store import TrainingRunStore


def _fail(code):
    raise StorageResourceError(code)


def _read_bound(directory, name, size, sha):
    with directory.file(name, os.O_RDONLY) as fd:
        return _check_file(directory, name, fd, size, sha)


def _check_file(directory, name, fd, size, sha):
    before = directory.same_file(name, fd)
    if before.st_size != size:
        _fail("reclamation_object_changed")
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        block = os.read(fd, min(remaining, 1 << 20))
        if not block:
            _fail("reclamation_object_changed")
        digest.update(block)
        remaining -= len(block)
    if os.read(fd, 1):
        _fail("reclamation_object_changed")
    after = directory.same_file(name, fd)
    if sha != digest.hexdigest() or publications._state(before) != publications._state(after):
        _fail("reclamation_object_changed")
    return native._identity(before)


def _capture(directory, publication_id, scope):
    bytes_present, reservation = publications._record(directory, publication_id, scope)
    if reservation.get("reclamation") == "reclaimed" or "owner.json" not in publications._entries(directory):
        _fail("reclamation_unavailable")
    marker = publications.reclamation_marker(directory, publication_id, scope)
    meta = publications.read_file(directory, "manifest.json", limit=publications.MAX_METADATA_BYTES)
    manifest = json.loads(meta)
    if (publications.canonical(manifest) != meta or manifest.get("scope_id") != scope
            or manifest.get("publication_id") != publication_id):
        _fail("reclamation_object_changed")
    assets = manifest["files"]
    if type(assets) is not list or not 1 <= len(assets) <= publications.file_limit_for_charge(reservation["charge"]):
        _fail("reclamation_object_changed")
    names = set()
    present = publications._entries(directory)
    remaining = []
    for row in assets:
        domain._fields(row, ("name", "size", "sha256"))
        name, size, sha = row["name"], row["size"], row["sha256"]
        if (type(name) is not str or not publications._LEAF.fullmatch(name) or name in names
                or name in {"reservation.json", "manifest.json", "owner.json"} or name not in reservation["files"]):
            _fail("reclamation_object_changed")
        names.add(name)
        domain._integer(size, 0, reservation["charge"])
        domain._sha(sha)
        if name in present:
            identity = _read_bound(directory, name, size, sha)
            remaining.append((name, size, sha, identity))
        elif "reclamation" not in reservation:
            _fail("reclamation_object_changed")
    needed = len(marker) * (2 - len(present & {publications.RECLAMATION, publications.RECLAMATION_PENDING}))
    if bytes_present + needed > reservation["charge"]:
        _fail("reclamation_metadata_capacity")
    return marker, remaining


def _preview(project, publication_id, *, store=None, lake_state=None):
    publications._id(publication_id)
    state = inventory(project, store=store, lake_state=lake_state)
    resource = next((item for item in state["items"]
                     if (item["kind"], item["id"]) == ("provider_publication", publication_id)), None)
    if resource is None:
        _fail("reclamation_unavailable")
    blockers = resource["blocking_reasons"]
    token = None
    reclaimable_bytes = 0
    if not blockers and resource["state"] in ("retained", "interrupted"):
        with publications._namespace(project.provider_dataset_destination()) as parent, parent.child(publication_id) as stage:
            marker, remaining = _capture(stage, publication_id, project.scope_id)
        token = publications.digest(domain._canonical([
            "trainer-provider-reclamation-v1", marker.decode(), resource["state"], resource["references"], remaining,
        ]))
        reclaimable_bytes = sum(item[1] for item in remaining)
    return {"project_scope": project.scope_id, "kind": "provider_publication", "resource_id": publication_id,
            "preview_token": token,
            "state": resource["state"], "reclaimable_bytes": reclaimable_bytes,
            "blocking_reasons": blockers, "references": resource["references"]}


def preview(project, publication_id):
    return _preview(project, publication_id)


def _publish_marker(stage, name, marker, *, pending=publications.RECLAMATION_PENDING):
    if name in publications._entries(stage):
        if publications.read_file(stage, name, limit=len(marker)) != marker:
            _fail("reclamation_object_changed")
        return
    if pending not in publications._entries(stage):
        identity = publications._write(stage, pending, marker, {})
    else:
        if publications.read_file(stage, pending, limit=len(marker)) != marker:
            _fail("reclamation_object_changed")
        with stage.file(pending, os.O_RDONLY) as fd:
            identity = native._identity(os.fstat(fd))
    if stage.fd is not None:
        stage.publish(pending, name, identity=identity)
    else:
        from .training_process_windows import _open_relative_file, _rename_open_file

        fd = _open_relative_file(stage.windows_handle, pending, os.O_RDONLY, delete=True)
        _rename_open_file(fd, name, (int(identity["device"]), int(identity["inode"])))
        stage.check()


def _remove_asset(stage, name, size, digest, expected):
    if stage.fd is not None:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=stage.fd)
        try:
            if _check_file(stage, name, fd, size, digest) != expected:
                _fail("reclamation_object_changed")
            os.unlink(name, dir_fd=stage.fd)
            os.fsync(stage.fd)
        finally:
            os.close(fd)
    else:
        from .training_process_windows import _native_files, _native_result, _open_relative_file
        import msvcrt

        fd = _open_relative_file(stage.windows_handle, name, os.O_RDONLY, delete=True)
        try:
            if _check_file(stage, name, fd, size, digest) != expected:
                _fail("reclamation_object_changed")
            c, _, n, status_type = _native_files()
            status, delete = status_type(), c.c_ubyte(1)
            result = n.NtSetInformationFile(msvcrt.get_osfhandle(fd), c.byref(status), c.byref(delete), 1, 13)
            _native_result(result, c, n)
        finally:
            os.close(fd)
        stage.check()


def confirm(project, publication_id, preview_token):
    publications._id(publication_id)
    publications._id(preview_token)
    store = TrainingRunStore.open(project=project, writable=True, inspect_pending=True)
    lake = ModelLake(project)
    scope = project.scope_id
    destination = project.provider_dataset_destination()
    with submissions.lease(store), lake._locked(create=True) as lake_dir, publications._namespace(destination) as parent:
        with ownership.initialization_lock(parent.path):
            state = lake._read(lake_dir)
            previous = _preview(project, publication_id, store=store, lake_state=state)
            if previous["preview_token"] != preview_token:
                _fail("reclamation_preview_stale")
            if publications._account(parent, scope)["reclaimed"] >= publications.MAX_RECLAIMED:
                _fail("reclamation_history_capacity")
            with parent.child(publication_id) as stage:
                marker, remaining = _capture(stage, publication_id, scope)
                fresh = publications.digest(domain._canonical([
                    "trainer-provider-reclamation-v1", marker.decode(), previous["state"],
                    previous["references"], remaining,
                ]))
                if fresh != preview_token:
                    _fail("reclamation_preview_stale")
                _publish_marker(stage, publications.RECLAMATION, marker)
                try:
                    for name, size, sha, identity in remaining:
                        _remove_asset(stage, name, size, sha, identity)
                    _publish_marker(stage, publications.RECLAIMED, marker)
                except OSError:
                    _fail("reclamation_interrupted")
                _, receipt = publications._record(stage, publication_id, scope)
                if receipt.get("reclamation") != "reclaimed":
                    _fail("reclamation_object_changed")
    return {"project_scope": scope, "kind": "provider_publication", "resource_id": publication_id, "state": "reclaimed",
            "reclaimed_bytes": previous["reclaimable_bytes"]}

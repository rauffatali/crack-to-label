"""Read committed Trainer evidence through the same directory ownership checks as publication."""

from contextlib import contextmanager
import hashlib
import os

from .training_run_paths import _file_state

from . import training_run as domain, training_runtime as native, training_workspace as workspace
from .training_output_broker import JOURNAL, METADATA_RESERVATION, PUBLISHED_NAMES
from .training_initialization import weight_parent, validate_parent_output


class VerifiedRunOutput:
    def __init__(self, directory, rows, reclamation=None, *, artifact_cleanup_state=None):
        self.directory = directory
        self.rows = {name: (size, sha) for name, size, sha in rows}
        self.reclamation = reclamation
        self.artifact_cleanup_state = artifact_cleanup_state
        if reclamation:
            from .training_workspace_reclamation import preserves_weights
            if preserves_weights(reclamation[1]):
                self.artifact_cleanup_state = "cleared" if reclamation[0] == "reclaimed" else "interrupted"

    def artifacts(self):
        items = []
        original = ({name: (size, sha) for name, size, sha in self.reclamation[3]}
                    if self.reclamation else self.rows)
        for role, filename in PUBLISHED_NAMES.items():
            name = f"artifacts/{filename}"
            entry = original.get(name)
            if entry is not None:
                size, sha = entry
                record = {"role": role, "bytes": size, "sha256": sha}
                if name not in self.rows:
                    record["availability"] = "reclaimed"
                items.append(record)
        return items

    def read(self, section, filename, *, limit):
        entry = self.rows.get(f"{section}/{filename}")
        if entry is None:
            domain._fail("provider_output_invalid")
        size, sha = entry
        if size > limit:
            domain._fail("provider_quota_exceeded")
        with self.directory.child(section) as folder:
            data = workspace._read(folder, filename, limit)
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
            domain._fail("provider_output_invalid")
        return data

    def copy_checkpoint(self, role, destination, pending):
        """Transfer one verified framework role through pinned handles."""
        if role not in ("best", "last"):
            domain._fail("provider_output_invalid")
        name = PUBLISHED_NAMES[role]
        entry = self.rows.get(f"artifacts/{name}")
        if entry is None:
            domain._fail("provider_output_invalid")
        size, sha = entry
        if not 1 <= size <= 160 << 20:
            domain._fail("provider_quota_exceeded")
        with self.directory.child("artifacts") as artifacts:
            with artifacts.file(name, os.O_RDONLY) as source:
                before = os.fstat(source)
                digest = hashlib.sha256()
                remaining = size
                with destination.file(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL) as target:
                    while remaining:
                        block = os.read(source, min(remaining, 1 << 20))
                        if not block:
                            domain._fail("provider_output_invalid")
                        remaining -= len(block)
                        digest.update(block)
                        view = memoryview(block)
                        while view:
                            count = os.write(target, view)
                            if not count:
                                domain._fail("provider_output_invalid")
                            view = view[count:]
                    os.fsync(target)
                if (before.st_size != size or os.read(source, 1)
                        or _file_state(os.fstat(source)) != _file_state(before)
                        or digest.hexdigest() != sha):
                    domain._fail("provider_output_invalid")

    def execution(self, run):
        entry = self.rows.get("config/" + JOURNAL)
        if entry is None:
            return None
        limit = workspace.LOCAL_METADATA_BYTES if workspace.workspace_limits(self.directory)[0] == workspace.LOCAL_WORKSPACE_BYTES else METADATA_RESERVATION
        lines = self.read("config", JOURNAL, limit=limit).splitlines()
        if not lines:
            domain._fail("provider_output_invalid")
        record = domain._decode(lines[0], limit=limit, depth=20)
        if record.get("event") != "open":
            domain._fail("provider_output_invalid")
        execution = record["payload"]["execution"]
        if execution is None:
            return None
        if (hashlib.sha256(domain._canonical(execution)).hexdigest() != run["result"]["request_sha256"]
                or execution["plan"] != run["plan"]):
            domain._fail("provider_output_invalid")
        return execution


def verify_workspace_owner(directory, run):
    owner = domain._decode(workspace._read(directory, "owner.json", 8192))
    expected = {"run_id": run["run_id"], "scope_id": run["scope_id"], "store_id": run["store_id"],
                "launch_nonce": run["launch"]["nonce"], "controller_id": run["launch"]["controller_id"],
                "identity": directory.identity, "request_sha256": run["executor_identity"]["request_sha256"]}
    if any(owner.get(key) != value for key, value in expected.items()):
        domain._fail("ownership_unverified")


def verify_parent_evidence(output, run):
    from .training_continuation import continuation_of, validate_output

    parent = weight_parent(run["plan"])
    continuation = continuation_of(run["plan"])
    source = parent or continuation
    if source is not None and "evaluation" not in run:
        execution = output.execution(run)
        if (execution is None or any(execution.get("software", {}).get(key) != source[key]
                                     for key in ("ultralytics_version", "torch_version"))
                or continuation is not None and execution.get("artifact_policy", {}).get("schema_version") != 5):
            domain._fail("provider_output_invalid")
        summary = domain._decode(output.read("artifacts", "summary.json", limit=16384))
        validate_parent_output(parent, summary.get("parent_checkpoint"), settings=run["plan"].get("research_settings"))
        validate_output(continuation, summary.get("continuation"),
                        run["result"]["completed_epochs"] if continuation is not None else 0)


@contextmanager
def open_verified_output(store, run, *, allow_reclaimed=False):
    from .storage_resources import StorageResourceError
    from .training_workspace_reclamation import proof, preserves_weights

    from .training_history_archive import assert_retained

    if run["state"] != "SUCCEEDED" or run["execution_kind"] != domain.PROVIDER_KIND:
        domain._fail("run_not_found")
    assert_retained(store, run_id=run["run_id"])
    with native._pin(store._root) as root, root.child("work") as work, work.child(run["run_id"]) as directory:
        verify_workspace_owner(directory, run)
        try:
            reclamation = proof(directory, run)
        except StorageResourceError:
            domain._fail("provider_output_invalid")
        if reclamation is None:
            rows = workspace.inventory(directory)
            digest = hashlib.sha256(domain._canonical([list(row) for row in rows])).hexdigest()
            if digest != run["result"]["output_sha256"]:
                domain._fail("provider_output_invalid")
        else:
            if not allow_reclaimed and not preserves_weights(reclamation[1]):
                domain._fail("provider_output_invalid")
            rows = reclamation[2]
        output = VerifiedRunOutput(directory, rows, reclamation)
        verify_parent_evidence(output, run)
        yield output

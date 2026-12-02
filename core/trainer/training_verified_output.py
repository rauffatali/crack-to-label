"""Read committed Trainer evidence through the same directory ownership checks as publication."""

from contextlib import contextmanager
import hashlib

from . import training_run as domain, training_runtime as native, training_workspace as workspace
from .training_output_broker import JOURNAL, METADATA_RESERVATION


ROLE_FILES = {role: filename for role, filename, _ in
              (*workspace.ARTIFACT_ROLES, *workspace.SCIENTIFIC_CHECKPOINT_ROLES)}


class VerifiedRunOutput:
    def __init__(self, directory, rows):
        self.directory = directory
        self.rows = {name: (size, sha) for name, size, sha in rows}

    def artifacts(self):
        items = []
        for role, filename in ROLE_FILES.items():
            entry = self.rows.get(f"artifacts/{filename}")
            if entry is not None:
                size, sha = entry
                items.append({"role": role, "bytes": size, "sha256": sha})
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

    def execution(self, run):
        entry = self.rows.get("config/" + JOURNAL)
        if entry is None:
            return None
        lines = self.read("config", JOURNAL, limit=METADATA_RESERVATION).splitlines()
        if not lines:
            domain._fail("provider_output_invalid")
        record = domain._decode(lines[0], limit=METADATA_RESERVATION, depth=20)
        if record.get("event") != "open":
            domain._fail("provider_output_invalid")
        execution = record["payload"]["execution"]
        if execution is None:
            return None
        if (hashlib.sha256(domain._canonical(execution)).hexdigest() != run["result"]["request_sha256"]
                or execution["plan"] != run["plan"]):
            domain._fail("provider_output_invalid")
        return execution


@contextmanager
def open_verified_output(store, run):
    if run["state"] != "SUCCEEDED" or run["execution_kind"] != domain.PROVIDER_KIND:
        domain._fail("run_not_found")
    run_id = run["run_id"]
    with native._pin(store._root) as root, root.child("work") as work, work.child(run_id) as directory:
        owner = domain._decode(workspace._read(directory, "owner.json", 8192))
        expected = {"run_id": run_id, "scope_id": run["scope_id"], "store_id": run["store_id"],
                    "launch_nonce": run["launch"]["nonce"], "controller_id": run["launch"]["controller_id"],
                    "identity": directory.identity, "request_sha256": run["executor_identity"]["request_sha256"]}
        if any(owner.get(key) != value for key, value in expected.items()):
            domain._fail("ownership_unverified")
        rows = workspace.inventory(directory)
        digest = hashlib.sha256(domain._canonical([list(row) for row in rows])).hexdigest()
        if digest != run["result"]["output_sha256"]:
            domain._fail("provider_output_invalid")
        yield VerifiedRunOutput(directory, rows)

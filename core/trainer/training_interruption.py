"""Supervisor-owned, bounded epoch checkpoints; never scientific completion output."""
import hashlib
import os

from . import training_run as d


def enabled(execution):
    from .training_capacity import LOCAL_RESEARCH_RECIPE
    if type(execution) is not dict or type(execution.get("artifact_policy")) is not dict:
        return False
    return (execution["artifact_policy"].get("schema_version") == 5
            and execution.get("execution_profile") == "trusted-local-v1"
            and execution.get("recipe_profile") == LOCAL_RESEARCH_RECIPE
            and "evaluation" not in execution)


def admitted(run):
    from .training_capacity import LOCAL_RESEARCH_RECIPE
    admission = run.get("submission_admission") or {}
    return (run["execution_kind"] == d.PROVIDER_KIND and "evaluation" not in run
            and "submission" in run and admission.get("profile") == "trusted-local-v1"
            and admission.get("recipe") == LOCAL_RESEARCH_RECIPE)


def validate_fact(value):
    from .training_workspace import RESUME_ARTIFACT_ROLE
    d._fields(value, ("phase_epoch", "bytes", "sha256"))
    d._integer(value["phase_epoch"], 1, 499)
    d._integer(value["bytes"], 1, RESUME_ARTIFACT_ROLE[2])
    d._sha(value["sha256"])


def filename(value):
    validate_fact(value)
    return f"recovery-{value['phase_epoch']:03}.pt"


def _measure(directory, name, *, size, limit, target=None, contents=False):
    d._integer(size, 1, limit)
    digest = hashlib.sha256()
    data = bytearray() if contents else None
    with directory.file(name, os.O_RDONLY) as source:
        before = directory.same_file(name, source)
        if before.st_size != size:
            d._fail("provider_output_invalid")
        remaining = size
        while remaining:
            part = os.read(source, min(remaining, 1 << 20))
            if not part:
                d._fail("provider_output_invalid")
            remaining -= len(part)
            digest.update(part)
            if contents:
                data.extend(part)
            if target is not None:
                view = memoryview(part)
                while view:
                    written = os.write(target, view)
                    if written <= 0:
                        d._fail("provider_output_invalid")
                    view = view[written:]
        after = directory.same_file(name, source)
        if (os.read(source, 1) or (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            d._fail("provider_output_invalid")
    return digest.hexdigest(), bytes(data) if contents else None


def describe_checkpoint(weights, phase_epoch, *, limit):
    with weights.file("last.pt", os.O_RDONLY) as fd:
        size = os.fstat(fd).st_size
    sha, _ = _measure(weights, "last.pt", size=size, limit=limit)
    result = {"phase_epoch": phase_epoch, "bytes": size, "sha256": sha}
    validate_fact(result)
    return result


def copy_checkpoint(weights, cache, fact, *, limit):
    """A new filename is never authority until its durable registry event commits."""
    validate_fact(fact)
    name = filename(fact)
    try:
        with cache.file(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL) as target:
            digest, _ = _measure(weights, "last.pt", size=fact["bytes"], limit=limit, target=target)
            if digest != fact["sha256"]:
                d._fail("provider_output_invalid")
            os.fsync(target)
        if cache.fd is not None:
            os.fsync(cache.fd)
        read_checkpoint(cache, fact, limit=limit, contents=False)
    except OSError as exc:
        raise d.TrainingRunError("provider_output_invalid") from exc


def read_checkpoint(cache, fact, *, limit, contents=True):
    validate_fact(fact)
    try:
        digest, raw = _measure(cache, filename(fact), size=fact["bytes"], limit=limit, contents=contents)
        if digest != fact["sha256"]:
            d._fail("provider_output_invalid")
        return raw
    except OSError as exc:
        raise d.TrainingRunError("provider_output_invalid") from exc


def discard_previous(cache, fact):
    from . import storage_reclamation as reclamation
    from .storage_resources import StorageResourceError
    name = filename(fact)
    try:
        identity = reclamation._read_bound(cache, name, fact["bytes"], fact["sha256"])
        reclamation._remove_asset(cache, name, fact["bytes"], fact["sha256"], identity)
    except (OSError, StorageResourceError) as exc:
        raise d.TrainingRunError("provider_output_invalid") from exc


def latest(run):
    return (run.get("launch") or {}).get("recovery_checkpoint")


def recovery_id(run):
    fact = latest(run)
    if fact is None:
        d._fail("provider_preflight_failed")
    return hashlib.sha256(d._canonical({"domain": "trainer_interrupted_checkpoint_v1",
        "run_id": run["run_id"], "store_id": run["store_id"], "scope_id": run["scope_id"],
        "launch_nonce": run["launch"]["nonce"], "request_sha256": run["executor_identity"]["request_sha256"],
        "checkpoint": fact})).hexdigest()


def eligible(run):
    launch = run.get("launch") or {}
    return (admitted(run) and run["state"] in ("FAILED", "CANCELLED", "INTERRUPTED")
            and (launch.get("process_exit") is not None or launch.get("recovery_cessation") is not None)
            and launch.get("worker_identity") is not None
            and launch.get("admitted_at") is not None and latest(run) is not None
            and (run.get("error") or {}).get("code") != "cancellation_requires_intervention")

def verify_retained_checkpoint(store, run, *, contents=False):
    """Check only the committed checkpoint through its owned workspace."""
    from . import training_runtime as runtime
    from .training_verified_output import verify_workspace_owner
    from .training_capacity import production_envelope
    from models.ultralytics.train.model_support import resolve_model_target
    fact = latest(run)
    if fact is None:
        d._fail("provider_preflight_failed")
    model = resolve_model_target(d._plan.training_plan_from_dict(run["plan"]).model_identity)
    limit = production_envelope(model.resource_name).file
    with runtime._pin(runtime._store(store)) as root, root.child("work") as work, work.child(run["run_id"]) as directory:
        verify_workspace_owner(directory, run)
        with directory.child("cache") as cache:
            return read_checkpoint(cache, fact, limit=limit, contents=contents)

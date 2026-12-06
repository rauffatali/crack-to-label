"""Live supervisor capacity capabilities; serialized limits are evidence, not authority."""

from dataclasses import dataclass
import os
import threading

from core.trainer import training_run as d


ROLE_CEILINGS = {"summary": 16384, "metrics": 65536, "checkpoint": 1048576}
STAGING_CEILING = 4 * 1024 * 1024
METADATA_BYTES = 65536
PRODUCTION_ROLE_CEILINGS = {"summary": 16384, "metrics": 524288, "checkpoint": 64 * 1024**2}
PRODUCTION_STAGING_BYTES = 4 * PRODUCTION_ROLE_CEILINGS["checkpoint"]
PRODUCTION_STAGING_INODES = 256
PRODUCTION_RUNTIME_LIMIT_SECONDS = 24 * 60 * 60
PRODUCTION_PROFILES = {
    f"{family}{scale}{suffix}.pt": f"{family}{scale}-{task}-cpu-v1"
    for family in ("yolov8", "yolo11", "yolo26")
    for scale in ("n", "s", "m", "l", "x")
    for suffix, task in (("", "detect"), ("-seg", "segment"))
}


def scientific_roles(checkpoint_limit):
    return {"summary": PRODUCTION_ROLE_CEILINGS["summary"], "metrics": PRODUCTION_ROLE_CEILINGS["metrics"],
            "best": checkpoint_limit, "last": checkpoint_limit}


@dataclass(frozen=True, slots=True)
class ProductionTiming:
    startup: int = 10
    heartbeat: int = 30
    training: int = 90
    cpu: int = 75
    cancellation_grace: int = 1
    transfer: int = 30
    cleanup: int = 3

    @property
    def namespace(self):
        return self.startup + 5 + self.training + self.cleanup


PRODUCTION_TIMING = ProductionTiming()

SMOKE_RECIPE = "cpu-smoke-v1"
RESEARCH_RECIPE = "cpu-research-v1"
TRUSTED_RESEARCH_RECIPE = "trusted-research-v1"
EXTENDED_RESEARCH_RECIPE = "trusted-cpu-research-v2"
RESEARCH_RECIPES = (RESEARCH_RECIPE, TRUSTED_RESEARCH_RECIPE, EXTENDED_RESEARCH_RECIPE)
TRUSTED_RESEARCH_EPOCHS = 20
EXTENDED_RESEARCH_EPOCHS = 24
EXTENDED_RESEARCH_IMAGES = 112
EXTENDED_RESEARCH_IMAGE_EPOCHS = 448
TRUSTED_RESEARCH_BATCH = 4
EXTENDED_STAGING = frozenset((400 * 1024**2, 608 * 1024**2))
MAX_STAGING_BYTES = max(EXTENDED_STAGING)
MAX_FRAMEWORK_MEMORY = 8 * 1024**3


def validate_extended_workload(images, epochs, *, profile, accelerated):
    from .training_trusted_local import PROFILE

    if profile != PROFILE or accelerated:
        d._fail("provider_preflight_failed")
    if (type(images) is not int or type(epochs) is not int
            or not 2 <= images <= EXTENDED_RESEARCH_IMAGES or not 1 <= epochs <= EXTENDED_RESEARCH_EPOCHS
            or images * epochs > EXTENDED_RESEARCH_IMAGE_EPOCHS):
        d._fail("provider_quota_exceeded")


def validate_extended_plan(plan, *, profile, accelerated):
    split = plan.split_plan
    validate_extended_workload(len(split.train_member_ids) + len(split.validation_member_ids),
                               plan.training_config.epochs, profile=profile, accelerated=accelerated)


@dataclass(frozen=True, slots=True)
class ProductionEnvelope:
    checkpoint: int
    file: int
    staging: int
    combined: int
    memory: int


def _envelope_for_profile(profile):
    family_scale = profile.split("-", 1)[0]
    scale = family_scale[-1]
    if scale == "x":
        return ProductionEnvelope(160 << 20, 288 << 20, 608 << 20, 1 << 30, MAX_FRAMEWORK_MEMORY)
    if family_scale == "yolov8l":
        return ProductionEnvelope(96 << 20, 188 << 20, 400 << 20, 768 << 20, MAX_FRAMEWORK_MEMORY)
    return ProductionEnvelope(64 << 20, {"m": 112, "l": 124}.get(scale, 64) << 20,
                              PRODUCTION_STAGING_BYTES, 512 << 20, 6 << 30)


def production_envelope(resource_name):
    profile = PRODUCTION_PROFILES.get(resource_name)
    if profile is None:
        d._fail("executor_unavailable")
    return _envelope_for_profile(profile)


def production_timing(execution):
    recipe = execution.get("recipe_profile", SMOKE_RECIPE)
    if recipe in (TRUSTED_RESEARCH_RECIPE, EXTENDED_RESEARCH_RECIPE):
        from .training_trusted_local import is_trusted_local
        if not is_trusted_local(execution):
            d._fail("provider_preflight_failed")
        if recipe == EXTENDED_RESEARCH_RECIPE:
            files = len(execution["files"])
            plan = execution["plan"]
            epochs = plan["training_config"]["epochs"]
            split = plan["split_plan"]
            validate_extended_workload(len(split["train_member_ids"]) + len(split["validation_member_ids"]), epochs,
                                       profile=execution["execution_profile"], accelerated="accelerator" in execution)
            envelope = production_envelope(execution["model"]["resource_name"])
            # File verification and durable run replay consume deadline alongside checkpoint I/O.
            transfer = min(300, 60 + 4 * ((files + 7) // 8) + 4 * epochs + envelope.checkpoint // (8 << 20))
            return ProductionTiming(heartbeat=60, training=1200, cpu=1080, transfer=transfer)
        return ProductionTiming(heartbeat=60, training=600, cpu=540, transfer=60)
    if recipe == RESEARCH_RECIPE:
        return ProductionTiming(heartbeat=60, training=240, cpu=180, transfer=60)
    if recipe != SMOKE_RECIPE:
        d._fail("provider_preflight_failed")
    if production_envelope(execution["model"]["resource_name"]).staging in EXTENDED_STAGING:
        return ProductionTiming(heartbeat=45, training=150, cpu=120, transfer=60)
    return PRODUCTION_TIMING


def production_staged_file_limit(resource_name):
    return production_envelope(resource_name).file


@dataclass(frozen=True, slots=True)
class ProductionBudget:
    """Pre-launch charge for a bounded profile. A budget carries no native authority."""

    profile: str
    staging_bytes: int
    staging_inodes: int
    retained_bytes: int
    input_bytes: int
    stream_buffer_bytes: int
    adapter_buffer_bytes: int
    process_memory_bytes: int
    checkpoint_load_bytes: int

    @property
    def peak_bytes(self):
        return self.input_bytes + self.staging_bytes + self.retained_bytes


def _adapter_bytes(roles):
    # CSV decoding, parsed rows and canonical output coexist during normalization.
    return 16 * roles["metrics"] + 2 * roles["summary"]


def production_budget(request):
    from . import training_workspace as w
    from models.ultralytics.train.model_support import resolve_model_target

    if type(request) is not w.ExecutionRequest:
        d._fail("provider_preflight_failed")
    execution = request.to_dict()
    policy = execution.get("artifact_policy", {})
    staging = execution.get("producer_staging")
    if policy.get("schema_version") not in w.RETAINED_POLICY_VERSIONS or staging is None:
        d._fail("provider_preflight_failed")
    plan = d._plan.training_plan_from_dict(execution["plan"])
    target = resolve_model_target(plan.model_identity)
    profile = PRODUCTION_PROFILES.get(target.resource_name)
    if profile is None:
        d._fail("executor_unavailable")
    required_roles = sorted(PRODUCTION_ROLE_CEILINGS) if policy["schema_version"] == 3 else ["metrics", "summary"]
    if (execution["model"] != {"resource_name": target.resource_name, "checkpoint_input": target.resource_name}
            or execution["recipe"] != plan.training_config.to_dict()
            or policy["required_roles"] != required_roles
            or any(limit == 0 for limit in policy["roles"].values())):
        d._fail("provider_preflight_failed")
    # Best, last and one temporary checkpoint may coexist with framework state.
    envelope = production_envelope(target.resource_name)
    production_timing(execution)
    staging_bytes = envelope.staging
    staging_inodes = PRODUCTION_STAGING_INODES
    if staging["capacity_bytes"] != staging_bytes or staging["inode_limit"] != staging_inodes:
        d._fail("provider_quota_exceeded")
    allocated = lambda size: ((size + 4095) // 4096) * 4096
    from .evaluation import checkpoint_binding
    checkpoint_load = 2 * allocated(checkpoint_binding(execution)[0])
    process_memory = envelope.memory
    if "accelerator" in execution:
        from .training_gpu import HOST_MEMORY
        process_memory = HOST_MEMORY
    budget = ProductionBudget(
        profile, staging_bytes, staging_inodes,
        sum(allocated(limit) for limit in policy["roles"].values()) + METADATA_BYTES,
        sum(allocated(row[1]) for row in execution["files"]), 64 * 1024, _adapter_bytes(policy["roles"]),
        process_memory, checkpoint_load)
    if (budget.peak_bytes > (envelope.combined if staging_bytes in EXTENDED_STAGING else w.MAX_BYTES)
            or budget.input_bytes + budget.retained_bytes > w.MAX_BYTES
            or any(policy["roles"].get(role, 0) > envelope.checkpoint for role in ("checkpoint", "best", "last"))
            or checkpoint_load + budget.adapter_buffer_bytes > process_memory // 4):
        d._fail("provider_quota_exceeded")
    return budget


def _approval(value):
    d._fields(value, ("schema_version", "roles", "aggregate_bytes", "staging_bytes",
                      "staging_inodes", "metadata_bytes"))
    d._integer(value["schema_version"], 1, 1)
    roles = value["roles"]
    if type(roles) is not dict or not roles or not roles.keys() <= ROLE_CEILINGS.keys():
        d._fail("provider_preflight_failed")
    for role, size in roles.items():
        d._integer(size, 0, ROLE_CEILINGS[role])
    d._integer(value["aggregate_bytes"], 1, sum(ROLE_CEILINGS.values()))
    d._integer(value["staging_bytes"], 4096, STAGING_CEILING)
    d._integer(value["staging_inodes"], len(roles)+2, 32)
    d._integer(value["metadata_bytes"], METADATA_BYTES, METADATA_BYTES)
    if (sum(roles.values()) != value["aggregate_bytes"] or value["staging_bytes"] % 4096
            or value["staging_bytes"] < value["aggregate_bytes"]+4096):
        d._fail("provider_quota_exceeded")
    return value


def validate_record(value):
    """Validate retained evidence without reconstructing an executable capability."""
    d._guard(value, limit=8192, depth=12)
    d._fields(value, ("schema_version", "context", "binding", "limits", "accounting"))
    d._integer(value["schema_version"], 1, 1)
    from .training_trusted_local import base_context
    profile = base_context(value["context"])
    production = profile in PRODUCTION_PROFILES.values()
    if not production and value["context"] != "controlled_synthetic_v1":
        d._fail("provider_preflight_failed")
    envelope = _envelope_for_profile(profile) if production else None
    limits = _production_limits(value["limits"], envelope) if production else _approval(value["limits"])
    binding = value["binding"]
    d._fields(binding, ("store_id", "scope_id", "run_id", "launch_nonce", "controller_id",
                       "worker_identity", "request_sha256", "plan_digest", "admission_revision",
                       "workspace_identity"))
    for field in ("store_id", "run_id", "launch_nonce", "controller_id"):d._uuid(binding[field])
    for field in ("scope_id", "request_sha256", "plan_digest"):d._sha(binding[field])
    d._worker(binding["worker_identity"])
    d._identity(binding["workspace_identity"])
    d._integer(binding["admission_revision"], 1, 65535)
    charge = value["accounting"]
    d._fields(charge, ("existing_bytes", "peak_storage_bytes", "peak_transfer_bytes"))
    from . import training_workspace as w
    d._integer(charge["existing_bytes"], 0, w.MAX_BYTES)
    transfer = (64 * 1024 + _adapter_bytes(limits["roles"]) if production else 4 * limits["aggregate_bytes"])
    if (charge["peak_storage_bytes"] != charge["existing_bytes"] + limits["staging_bytes"]
            + limits["aggregate_bytes"] + limits["metadata_bytes"]
            or charge["peak_transfer_bytes"] != limits["staging_bytes"] + transfer + limits["metadata_bytes"]):
        d._fail("provider_quota_exceeded")
    ceiling = envelope.combined if production else w.MAX_BYTES
    d._integer(charge["peak_storage_bytes"], 1, ceiling)
    d._integer(charge["peak_transfer_bytes"], 1, ceiling if production else 16*1024*1024)
    return value


def _production_limits(value, envelope):
    d._fields(value, ("schema_version", "roles", "aggregate_bytes", "staging_bytes",
                      "staging_inodes", "metadata_bytes"))
    d._integer(value["schema_version"], 1, 1)
    reported_roles = value["roles"]
    if type(reported_roles) is not dict:
        d._fail("provider_preflight_failed")
    if reported_roles.keys() == {"summary", "metrics"}:
        roles = {role: PRODUCTION_ROLE_CEILINGS[role] for role in reported_roles}
    elif "checkpoint" in reported_roles:
        roles = PRODUCTION_ROLE_CEILINGS | {"checkpoint": envelope.checkpoint}
    else:
        roles = scientific_roles(envelope.checkpoint)
    d._fields(reported_roles, tuple(roles))
    for role, ceiling in roles.items():
        d._integer(value["roles"][role], 1, ceiling)
    aggregate = sum(value["roles"].values())
    d._integer(value["aggregate_bytes"], aggregate, aggregate)
    if (value["staging_bytes"], value["staging_inodes"], value["metadata_bytes"]) != (
            envelope.staging, PRODUCTION_STAGING_INODES, METADATA_BYTES):
        d._fail("provider_quota_exceeded")
    return value


def _binding(request, run, workspace):
    wire = run.to_dict()
    launch = wire["launch"]
    return {"store_id": wire["store_id"], "scope_id": wire["scope_id"], "run_id": run.run_id,
            "launch_nonce": launch["nonce"], "controller_id": launch["controller_id"],
            "worker_identity": launch["worker_identity"], "request_sha256": request.sha256,
            "plan_digest": wire["plan"]["plan_digest"], "admission_revision": run.revision,
            "workspace_identity": workspace._directory.identity}


def _empty(workspace, names):
    from .training_workspace import _names
    for name in names:
        with workspace._directory.child(name) as directory:
            if _names(directory):d._fail("cancellation_requires_intervention")


@dataclass(frozen=True, slots=True, init=False)
class CapacityGrant:
    encoded: bytes
    _issued: bytes
    _owner: tuple
    _authority: object
    _request: object
    _run: object
    _workspace: object

    def __new__(cls, *args, **kwargs):
        raise TypeError("Use supervisor authorization, never deserialize a capacity capability")

    def to_dict(self):
        if (type(self) is not CapacityGrant or type(getattr(self, "encoded", None)) is not bytes
                or self.encoded != getattr(self, "_issued", None)):
            d._fail("provider_preflight_failed")
        value = validate_record(d._decode(self.encoded, limit=8192, depth=12))
        if d._canonical(value) != self.encoded:d._fail("provider_preflight_failed")
        return value

    def check(self, request, run, workspace):
        limits = self.check_transaction(request, run, workspace)
        if workspace._runtime._store.get(run.run_id) != run:d._fail("run_conflict")
        record = self.to_dict()
        rows = workspace.check()
        if sum(row[1] for row in rows) > record["accounting"]["existing_bytes"] + limits["aggregate_bytes"] + limits["metadata_bytes"]:
            d._fail("provider_quota_exceeded")
        return limits

    def check_transaction(self, request, observed_run, workspace):
        """Consume the broker's freshly read durable run; never fetch or adopt another revision."""
        run = observed_run
        if type(run) is not d.TrainingRun:d._fail("provider_preflight_failed")
        record = self.to_dict()
        if (getattr(self, "_owner", None) != (os.getpid(), threading.get_ident())
                or request is not getattr(self, "_request", None)
                or run != getattr(self, "_run", None) or workspace is not getattr(self, "_workspace", None)):
            d._fail("run_conflict")
        cap = workspace._runtime
        from .training_runtime import VerifiedRuntime
        from .training_supervisor import TrainingRunSupervisor
        if type(cap) is not VerifiedRuntime or run.state != "RUNNING":
            d._fail("run_conflict")
        from .training_trusted_local import base_context, capacity_context, is_trusted_local, TrustedStage
        production = base_context(record["context"]) in PRODUCTION_PROFILES.values()
        binding = _binding(request, run, workspace)
        if production:
            from .training_namespace_owner import _NamespaceMount
            owner = self._authority
            observed = run.to_dict()["launch"]["process_exit"]
            execution = request.to_dict()
            profile = PRODUCTION_PROFILES.get(execution["model"]["resource_name"])
            expected_owner = TrustedStage if is_trusted_local(execution) else _NamespaceMount
            if (type(owner) is not expected_owner or observed is None or observed["exit_code"] != 0
                    or owner._worker_exit != (binding["worker_identity"]["pid"], 0)
                    or record["context"] != capacity_context(execution, profile)):
                d._fail("ownership_unverified")
            if is_trusted_local(execution):
                if type(owner) is not TrustedStage or cap._trusted_stage is not owner:
                    d._fail("ownership_unverified")
                owner.verify_quiescent()
            else:
                if type(owner) is not _NamespaceMount or cap._namespace_mount is not owner:
                    d._fail("ownership_unverified")
                owner.retained_mount()
            binding["admission_revision"] = record["binding"]["admission_revision"]
        elif (type(self._authority) is not TrainingRunSupervisor or cap._store is not self._authority._store
              or self._authority._closed):
            d._fail("run_conflict")
        cap._check()
        workspace._directory.check()
        _empty(workspace, ("cache", "logs"))
        if record["binding"] != binding:
            d._fail("run_conflict")
        value, limits = request.to_dict(), record["limits"]
        policy = value["artifact_policy"]
        from .training_workspace import RETAINED_POLICY_VERSIONS
        versions = RETAINED_POLICY_VERSIONS if production else (2,)
        if (policy["schema_version"] not in versions or policy["roles"] != limits["roles"]
                or policy["aggregate_bytes"] != limits["aggregate_bytes"]
                or value["producer_staging"]["capacity_bytes"] != limits["staging_bytes"]
                or value["producer_staging"]["inode_limit"] != limits["staging_inodes"]):
            d._fail("provider_quota_exceeded")
        return limits


def authorize_synthetic(authority, request, run, workspace, *, approved):
    """Explicit trusted approval, limited to an already owned synthetic run/lease."""
    from .training_supervisor import TrainingRunSupervisor
    from .training_runtime import VerifiedRuntime
    from . import training_workspace as w
    if (type(authority) is not TrainingRunSupervisor or type(request) is not w.ExecutionRequest
            or type(run) is not d.TrainingRun or type(workspace) is not w.Workspace
            or type(workspace._runtime) is not VerifiedRuntime
            or workspace._runtime._store is not authority._store):
        d._fail("provider_preflight_failed")
    limits = _approval(d._decode(d._canonical(approved)))
    wire = run.to_dict()
    if (wire["executor_identity"] != d.provider_executor(request.sha256)
            or wire["plan"] != request.to_dict()["plan"]
            or any(workspace._runtime._binding[key] != expected for key, expected in
                   (("run_id", run.run_id), ("store_id", wire["store_id"]), ("scope_id", wire["scope_id"]),
                    ("launch_nonce", wire["launch"]["nonce"]), ("controller_id", wire["launch"]["controller_id"])))):
        d._fail("run_conflict")
    rows = workspace.check()
    # Only the broker may allocate outside the private staging mount in this context.
    _empty(workspace, ("artifacts", "config", "cache", "logs"))
    if (len(rows)+len(limits["roles"])+2 > w.MAX_FILES
            or len(rows)+len(w.DIRECTORIES)+len(limits["roles"])+3 > w.MAX_OBJECTS):
        d._fail("provider_quota_exceeded")
    existing = sum(row[1] for row in rows)
    value = validate_record({"schema_version": 1, "context": "controlled_synthetic_v1",
        "binding": _binding(request, run, workspace), "limits": limits,
        "accounting": {"existing_bytes": existing,
            "peak_storage_bytes": existing+limits["staging_bytes"]+limits["aggregate_bytes"]+limits["metadata_bytes"],
            "peak_transfer_bytes": limits["staging_bytes"]+4*limits["aggregate_bytes"]+limits["metadata_bytes"]}})
    return _issue(authority, request, run, workspace, value)


def authorize_retained_production(owner, request, run, workspace, admission):
    budget = production_budget(request)
    d._integer(admission, 1, run.revision - 1)
    policy = request.to_dict()["artifact_policy"]
    limits = {"schema_version": 1, "roles": policy["roles"], "aggregate_bytes": policy["aggregate_bytes"],
              "staging_bytes": budget.staging_bytes, "staging_inodes": budget.staging_inodes,
              "metadata_bytes": METADATA_BYTES}
    binding = _binding(request, run, workspace)
    binding["admission_revision"] = admission
    _empty(workspace, ("artifacts", "config", "cache", "logs"))
    existing = sum(row[1] for row in workspace.check())
    from .training_trusted_local import capacity_context
    return _issue(owner, request, run, workspace, validate_record({
        "schema_version": 1, "context": capacity_context(request.to_dict(), budget.profile), "binding": binding, "limits": limits,
        "accounting": {"existing_bytes": existing,
                       "peak_storage_bytes": existing + budget.staging_bytes + limits["aggregate_bytes"] + METADATA_BYTES,
                       "peak_transfer_bytes": budget.staging_bytes + budget.stream_buffer_bytes
                       + budget.adapter_buffer_bytes + METADATA_BYTES}}))


def _issue(authority, request, run, workspace, value):
    result = object.__new__(CapacityGrant)
    encoded = d._canonical(value)
    for key, item in {"encoded": encoded, "_issued": encoded, "_owner": (os.getpid(), threading.get_ident()),
                      "_authority": authority, "_request": request, "_run": run, "_workspace": workspace}.items():
        object.__setattr__(result, key, item)
    result.check(request, run, workspace)
    return result


def resolve(request, run, workspace, capacity=None):
    from . import training_workspace as w
    if capacity is not None:
        if type(capacity) is not CapacityGrant:d._fail("provider_preflight_failed")
        return capacity.check(request, run, workspace)
    value = request.to_dict()
    policy = value.get("artifact_policy")
    staging = value.get("producer_staging", {"capacity_bytes": 2*1024*1024, "inode_limit": 32})
    if policy is not None and policy["schema_version"] != 1:
        d._fail("provider_preflight_failed")
    if staging["capacity_bytes"] > 2*1024*1024 or staging["inode_limit"] > 32:
        d._fail("executor_unavailable")
    return {"roles": {role: limit for role, _, limit in w.ARTIFACT_ROLES},
            "aggregate_bytes": w.MAX_ARTIFACT_BYTES, "staging_bytes": 2*1024*1024,
            "staging_inodes": 32, "metadata_bytes": METADATA_BYTES}

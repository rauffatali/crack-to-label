"""Retained, pinned provider workspaces separate from runtime ownership markers."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import os
import re
import stat

from core.trainer import training_run as d
from core.trainer import training_runtime as native


MAX_WORKSPACES = 16
PROJECT_WORKSPACE_BYTES = 2 * 1024**3
MAX_BYTES = 512 * 1024 * 1024
MAX_FILES = 256
RESEARCH_INPUT_FILES = 196
MAX_OBJECTS = 288
MAX_DEPTH = 4
DIRECTORIES = ("inputs", "config", "cache", "logs", "artifacts")
_LEAF = re.compile(r"[A-Za-z0-9_.-]{1,100}\Z")
_TOKEN = object()


ARTIFACT_ROLES = (("summary", "summary.json", 16384),
                  ("metrics", "metrics.jsonl", 65536),
                  ("checkpoint", "checkpoint.pt", 524288))
SCIENTIFIC_CHECKPOINT_ROLES = (("best", "best.pt", 160 << 20), ("last", "last.pt", 160 << 20))
RETAINED_POLICY_VERSIONS = (3, 4)
MAX_ARTIFACT_BYTES = sum(limit for _, _, limit in ARTIFACT_ROLES)


@dataclass(frozen=True, slots=True, repr=False)
class ArtifactPolicy:
    """Canonical output restrictions; this value grants no storage authority."""

    encoded: bytes

    def __post_init__(self):
        self.to_dict()

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict:
            d._fail("provider_preflight_failed")
        d._guard(value, limit=4096, depth=6)
        return cls(d._canonical(value))

    def to_dict(self):
        if type(self) is not ArtifactPolicy or type(self.encoded) is not bytes:
            d._fail("provider_preflight_failed")
        value = d._decode(self.encoded, limit=4096, depth=6)
        d._fields(value, ("schema_version", "roles", "aggregate_bytes", "max_artifacts",
                          "required_roles", "checkpoint_selection", "binding"))
        d._integer(value["schema_version"], 1, 4)
        limits = {role: limit for role, _, limit in ARTIFACT_ROLES}
        if value["schema_version"] == 2:
            from .training_capacity import ROLE_CEILINGS
            limits = ROLE_CEILINGS
        elif value["schema_version"] == 3:
            from .training_capacity import PRODUCTION_ROLE_CEILINGS
            limits = PRODUCTION_ROLE_CEILINGS | {"checkpoint": 160 << 20}
        elif value["schema_version"] == 4:
            from .training_capacity import scientific_roles
            limits = scientific_roles(160 << 20)
            if value["checkpoint_selection"] == "none":
                limits = {role: limits[role] for role in ("metrics", "summary")}
        roles = value["roles"]
        if (type(roles) is not dict or not roles or any(type(role) is not str for role in roles)
                or not roles.keys() <= limits.keys()):
            d._fail("provider_preflight_failed")
        for role, limit in roles.items():
            d._integer(limit, 0, limits[role])
        d._integer(value["aggregate_bytes"], 0, sum(limits.values()))
        d._integer(value["max_artifacts"], len(roles), len(roles))
        if value["aggregate_bytes"] != sum(roles.values()):
            d._fail("provider_preflight_failed")
        required = value["required_roles"]
        if (type(required) is not list or any(type(role) is not str for role in required)
                or required != sorted(set(required)) or not set(required) <= roles.keys()):
            d._fail("provider_preflight_failed")
        selection = "opaque_bytes" if "checkpoint" in roles else "none"
        if value["schema_version"] == 4:
            if roles.keys() != limits.keys() or required != ["metrics", "summary"]:
                d._fail("provider_preflight_failed")
            selection = "framework_roles" if "best" in roles else "none"
        if type(value["checkpoint_selection"]) is not str or value["checkpoint_selection"] != selection:
            d._fail("provider_preflight_failed")
        binding = value["binding"]
        d._fields(binding, ("plan_digest", "publication_id", "manifest_sha256", "checkpoint_sha256"))
        for digest in binding.values():
            d._sha(digest)
        if d._canonical(value) != self.encoded:
            d._fail("provider_preflight_failed")
        return value

    def validate_binding(self, execution):
        from .evaluation import checkpoint_binding
        expected = {"plan_digest": execution["plan"]["plan_digest"],
                    "publication_id": execution["publication_id"],
                    "manifest_sha256": execution["manifest_sha256"],
                    "checkpoint_sha256": checkpoint_binding(execution)[1]}
        if self.to_dict()["binding"] != expected:
            d._fail("provider_preflight_failed")


@dataclass(frozen=True, slots=True, repr=False)
class ExecutionRequest:
    """Immutable bytes and inputs; this value grants no filesystem authority."""

    encoded: bytes
    inputs: tuple

    def to_dict(self):
        if type(self.encoded) is not bytes or type(self.inputs) is not tuple:
            d._fail("provider_preflight_failed")
        value = d._decode(self.encoded, limit=49152, depth=10)
        fields = ("schema_version", "kind", "plan", "publication_id",
                  "manifest_sha256", "model", "recipe", "files")
        if type(value) is dict and "artifact_policy" in value:
            fields += ("artifact_policy",)
        if type(value) is dict and "producer_staging" in value:
            fields += ("producer_staging",)
        if type(value) is dict and "recipe_profile" in value:
            fields += ("recipe_profile",)
        if type(value) is dict and "accelerator" in value:
            fields += ("accelerator",)
        if type(value) is dict and "execution_profile" in value:
            fields += ("execution_profile",)
        if type(value) is dict and "cpu_policy" in value:
            from .training_cpu_policy import validate

            fields += ("cpu_policy",)
            validate(value["cpu_policy"])
            if "execution_profile" in value or "accelerator" in value:
                d._fail("provider_preflight_failed")
        if type(value) is dict and "software" in value:
            fields += ("software",)
            software = value["software"]
            d._fields(software, ("application_version", "python_version", "ultralytics_version", "torch_version"))
            for key, version in software.items():
                if key == "application_version" and version is None:
                    continue
                if type(version) is not str or re.fullmatch(r"[0-9][0-9A-Za-z.+-]{0,39}", version) is None:
                    d._fail("provider_preflight_failed")
        if type(value) is dict and "evaluation" in value:
            from .evaluation import validate_intent
            fields += ("evaluation",)
            validate_intent(value["evaluation"])
        d._fields(value, fields)
        schema = 3 if "execution_profile" in value else 2 if "accelerator" in value else 1
        d._integer(value["schema_version"], schema, schema)
        if value["kind"] != d.PROVIDER_KIND or d._canonical(value) != self.encoded:
            d._fail("provider_preflight_failed")
        plan = d._plan.training_plan_from_dict(value["plan"])
        d._sha(value["publication_id"])
        d._sha(value["manifest_sha256"])
        if type(value["model"]) is not dict or type(value["recipe"]) is not dict:
            d._fail("provider_preflight_failed")
        names, rows, total = [], [], 0
        for pair in self.inputs:
            if type(pair) is not tuple or len(pair) != 2:
                d._fail("provider_preflight_failed")
            name, data = pair
            if (type(name) is not str or not _LEAF.fullmatch(name) or name.startswith(".")
                    or type(data) is not bytes):
                d._fail("provider_preflight_failed")
            names.append(name)
            total += len(data)
            rows.append([name, len(data), hashlib.sha256(data).hexdigest()])
        from .training_capacity import EXTENDED_RESEARCH_IMAGES, EXTENDED_RESEARCH_RECIPE, RESEARCH_RECIPES
        recipe = value.get("recipe_profile")
        if "research_settings" in value["plan"] and recipe not in RESEARCH_RECIPES:
            d._fail("provider_preflight_failed")
        input_limit = (2 * EXTENDED_RESEARCH_IMAGES + 4 if recipe == EXTENDED_RESEARCH_RECIPE
                       else RESEARCH_INPUT_FILES if recipe in RESEARCH_RECIPES else MAX_FILES // 2)
        if (len(names) > input_limit or total > MAX_BYTES // 2 or len(set(names)) != len(names)
                or rows != sorted(rows) or value["files"] != rows):
            d._fail("provider_preflight_failed")
        if "artifact_policy" in value:
            policy = ArtifactPolicy.from_dict(value["artifact_policy"])
            policy.validate_binding(value)
            if ("evaluation" in value) != (value["artifact_policy"]["schema_version"] == 4
                                          and value["artifact_policy"]["checkpoint_selection"] == "none"):
                d._fail("provider_preflight_failed")
            if value["artifact_policy"]["schema_version"] in RETAINED_POLICY_VERSIONS and "producer_staging" not in value:
                d._fail("provider_preflight_failed")
        if "evaluation" in value and "artifact_policy" not in value:
            d._fail("provider_preflight_failed")
        if "producer_staging" in value:
            from .training_producer_staging import StagingIntent
            intent = StagingIntent.from_dict(value["producer_staging"])
            combined = MAX_BYTES
            if value.get("artifact_policy", {}).get("schema_version") in RETAINED_POLICY_VERSIONS:
                from .training_capacity import EXTENDED_STAGING, production_envelope
                envelope = production_envelope(value["model"].get("resource_name"))
                roles = value["artifact_policy"]["roles"]
                if any(roles.get(role, 0) > envelope.checkpoint for role in ("checkpoint", "best", "last")):
                    d._fail("provider_quota_exceeded")
                if intent.capacity_bytes != envelope.staging:
                    d._fail("provider_quota_exceeded")
                if envelope.staging in EXTENDED_STAGING and "recipe_profile" not in value:
                    d._fail("provider_preflight_failed")
                combined = max(MAX_BYTES, envelope.combined)
            if total + intent.capacity_bytes > combined or intent.inode_limit > MAX_OBJECTS:
                d._fail("provider_quota_exceeded")
        if "recipe_profile" in value:
            from .training_capacity import SMOKE_RECIPE, TRUSTED_RESEARCH_RECIPE
            if (value.get("artifact_policy", {}).get("schema_version") not in RETAINED_POLICY_VERSIONS
                    or value["recipe_profile"] not in (SMOKE_RECIPE, *RESEARCH_RECIPES)
                    or (value["recipe_profile"] in (TRUSTED_RESEARCH_RECIPE, EXTENDED_RESEARCH_RECIPE) and schema != 3)):
                d._fail("provider_preflight_failed")
        if schema == 3:
            from .training_trusted_local import validate_request
            validate_request(value, plan)
        elif schema == 2:
            from .training_gpu import validate_request
            validate_request(value, plan)
        return value

    @property
    def sha256(self):
        self.to_dict()
        return hashlib.sha256(self.encoded).hexdigest()


def _read(directory, name, limit):
    with directory.file(name, os.O_RDONLY) as fd:
        before = os.fstat(fd)
        if before.st_size > limit:
            d._fail("provider_quota_exceeded")
        parts, remaining = [], limit + 1
        while remaining:
            part = os.read(fd, min(65536, remaining))
            if not part:
                break
            parts.append(part)
            remaining -= len(part)
        after = os.fstat(fd)
        if (remaining == 0 or (before.st_size, before.st_mtime_ns) !=
                (after.st_size, after.st_mtime_ns)):
            d._fail("provider_output_invalid")
        return b"".join(parts)


def _write(directory, name, value):
    if type(value) is not bytes or len(value) > MAX_BYTES:
        d._fail("provider_quota_exceeded")
    with directory.file(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL) as fd:
        view = memoryview(value)
        while view:
            count = os.write(fd, view)
            if not count:
                d._fail("provider_output_invalid")
            view = view[count:]
        os.fsync(fd)


def _names(directory):
    directory.check()
    return set(os.listdir(directory.fd if directory.fd is not None else directory.path))


def inventory(directory, *, exclude=()):
    """Verify every object through retained handles; never repair unknown content."""
    files, used, objects = [], 0, 0

    def visit(parent, prefix, depth):
        nonlocal used, objects
        if depth > MAX_DEPTH:
            d._fail("provider_quota_exceeded")
        for name in sorted(_names(parent)):
            if not prefix and name in exclude:
                continue
            objects += 1
            if objects > MAX_OBJECTS:
                d._fail("provider_quota_exceeded")
            if not _LEAF.fullmatch(name) or name in (".", ".."):
                d._fail("provider_output_invalid")
            info = os.lstat(parent.path / name)
            if getattr(info, "st_file_attributes", 0) & 0x400:
                d._fail("unsafe_path")
            relative = prefix + name
            if stat.S_ISDIR(info.st_mode):
                with parent.child(name) as child:
                    if child.identity["device"] != directory.identity["device"]:
                        d._fail("unsafe_path")
                    visit(child, relative + "/", depth + 1)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                if len(files) >= MAX_FILES or used + info.st_size > MAX_BYTES:
                    d._fail("provider_quota_exceeded")
                digest = hashlib.sha256()
                with parent.file(name, os.O_RDONLY) as fd:
                    before = os.fstat(fd)
                    while True:
                        part = os.read(fd, 65536)
                        if not part:
                            break
                        used += len(part)
                        if used > MAX_BYTES:
                            d._fail("provider_quota_exceeded")
                        digest.update(part)
                    after = os.fstat(fd)
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        d._fail("provider_output_invalid")
                files.append((relative, before.st_size, digest.hexdigest()))
            else:
                d._fail("unsafe_path")
    visit(directory, "", 0)
    return tuple(files)


class Workspace:
    def __init__(self, token, runtime, directory, marker, inputs):
        if token is not _TOKEN:
            raise TypeError("pinned workspace authority required")
        self._runtime, self._directory, self._marker = runtime, directory, marker
        self._inputs = tuple(sorted(("inputs/" + name, len(value), hashlib.sha256(value).hexdigest())
                                    for name, value in inputs))

    def check(self):
        self._runtime._check()
        self._directory.check()
        if _read(self._directory, "owner.json", 8192) != self._marker:
            d._fail("runtime_conflict")
        if _names(self._directory) != {"owner.json", *DIRECTORIES}:
            d._fail("provider_output_invalid")
        rows = inventory(self._directory)
        if tuple(sorted(row for row in rows if row[0].startswith("inputs/"))) != self._inputs:
            d._fail("runtime_conflict")
        return rows

    def descriptor(self):
        self.check()
        return {"path": str(self._directory.path), "identity": self._directory.identity,
                "owner_sha256": hashlib.sha256(self._marker).hexdigest(),
                "inputs_sha256": hashlib.sha256(d._canonical([list(row) for row in self._inputs])).hexdigest()}

    def output_digest(self):
        rows = self.check()
        return hashlib.sha256(d._canonical([list(row) for row in rows])).hexdigest()


@contextmanager
def provision(runtime, *, request_sha256, inputs, research=False):
    """Reserve one finite charged slot; interrupted workspaces remain charged."""
    if type(runtime) is not native.VerifiedRuntime or runtime.execution_kind != d.PROVIDER_KIND:
        d._fail("runtime_conflict")
    runtime._check()
    d._sha(request_sha256)
    if runtime.request_sha256 != request_sha256 or type(inputs) is not tuple:
        d._fail("run_conflict")
    names = []
    used = 0
    for name, value in inputs:
        if type(name) is not str or not _LEAF.fullmatch(name) or name.startswith("."):
            d._fail("provider_preflight_failed")
        if type(value) is not bytes:
            d._fail("provider_preflight_failed")
        names.append(name)
        used += len(value)
    from .training_capacity import EXTENDED_RESEARCH_IMAGES
    input_limit = 2 * EXTENDED_RESEARCH_IMAGES + 4 if research else MAX_FILES // 2
    if len(set(names)) != len(names) or len(names) > input_limit or used > MAX_BYTES // 2:
        d._fail("provider_quota_exceeded")
    with ExitStack() as stack, native._guard_errors():
        root = runtime._directories[0]
        parent = stack.enter_context(root.child("work", create=True, existing=True))
        retained = _names(parent)
        from .storage_resources import StorageResourceError
        from .training_workspace_reclamation import COMPLETE, MAX_RECLAIMED, proof

        if len(retained) >= MAX_WORKSPACES + MAX_RECLAIMED:
            d._fail("provider_quota_exceeded")
        retained_bytes = 0
        retained_count = len(retained)
        for name in retained:
            d._uuid(name)
            with parent.child(name) as old:
                record = d._decode(_read(old, "owner.json", 8192))
                d._fields(record, ("schema_version", "store_id", "scope_id", "run_id", "launch_nonce",
                                   "controller_id", "request_sha256", "identity", "charge"))
                d._integer(record["schema_version"], 1, 1)
                for key in ("run_id", "store_id", "launch_nonce", "controller_id"):
                    d._uuid(record[key])
                for key in ("scope_id", "request_sha256"):
                    d._sha(record[key])
                if (record.get("run_id") != name or record.get("store_id") != runtime._binding["store_id"]
                        or record.get("scope_id") != runtime._binding["scope_id"]
                        or record.get("charge") != MAX_BYTES or record.get("identity") != old.identity):
                    d._fail("runtime_conflict")
                if COMPLETE in _names(old):
                    try:
                        reclaimed = proof(old, runtime._store.get(name).to_dict())
                    except StorageResourceError:
                        d._fail("runtime_conflict")
                    rows = reclaimed[2]
                    retained_count -= 1
                else:
                    rows = inventory(old)
                retained_bytes += sum(((size + 4095) // 4096) * 4096 for _, size, _ in rows)
                retained_bytes += MAX_OBJECTS * 4096
        if (retained_count >= MAX_WORKSPACES
                or retained_bytes + MAX_BYTES + MAX_OBJECTS * 4096 > PROJECT_WORKSPACE_BYTES):
            d._fail("provider_quota_exceeded")
        directory = stack.enter_context(parent.child(runtime._binding["run_id"], create=True))
        marker = d._canonical({"schema_version": 1, **runtime._binding,
            "request_sha256": request_sha256, "identity": directory.identity, "charge": MAX_BYTES})
        _write(directory, "owner.json", marker)
        children = {name: stack.enter_context(directory.child(name, create=True)) for name in DIRECTORIES}
        for name, value in inputs:
            _write(children["inputs"], name, value)
        cap = Workspace(_TOKEN, runtime, directory, marker, inputs)
        cap.check()
        yield cap
        cap.check()


@contextmanager
def open_admitted(descriptor, binding, request_sha256):
    """Reopen only the workspace descriptor authenticated by this launch transcript."""
    from pathlib import Path
    d._fields(descriptor, ("path", "identity", "owner_sha256", "inputs_sha256"))
    d._sha(descriptor["inputs_sha256"])
    d._identity(descriptor["identity"])
    d._sha(descriptor["owner_sha256"])
    path = Path(descriptor["path"])
    if (not path.is_absolute() or path.name != binding["run_id"]
            or path.parent.name != "work" or path.parent.parent.name != "v1"):
        d._fail("runtime_conflict")
    with native._pin(path) as directory:
        marker = _read(directory, "owner.json", 8192)
        expected = {"schema_version": 1, **binding, "request_sha256": request_sha256,
                    "identity": descriptor["identity"], "charge": MAX_BYTES}
        if (directory.identity != descriptor["identity"] or d._canonical(expected) != marker
                or hashlib.sha256(marker).hexdigest() != descriptor["owner_sha256"]
                or _names(directory) != {"owner.json", *DIRECTORIES}):
            d._fail("runtime_conflict")
        def check_inputs():
            rows = sorted(row for row in inventory(directory) if row[0].startswith("inputs/"))
            if hashlib.sha256(d._canonical([list(row) for row in rows])).hexdigest() != descriptor["inputs_sha256"]:
                d._fail("runtime_conflict")
        check_inputs()
        yield directory
        check_inputs()


def broker_requires_intervention(store, run, *, allow_empty=False):
    """Inspect retained provider state without creating, adopting or reclaiming outputs."""
    from .training_output_broker import requires_intervention
    wire = run.to_dict()
    expected = {"store_id": wire["store_id"], "scope_id": wire["scope_id"], "run_id": wire["run_id"],
                "launch_nonce": wire["launch"]["nonce"], "controller_id": wire["launch"]["controller_id"]}
    try:
        with native._pin(native._store(store)) as root, root.child("work") as work, work.child(run.run_id) as directory:
            record = d._decode(_read(directory, "owner.json", 8192))
            if (any(record.get(key) != value for key, value in expected.items())
                    or record.get("identity") != directory.identity
                    or record.get("request_sha256") != wire["executor_identity"]["request_sha256"]):
                return True
            if allow_empty:
                with directory.child("config") as config, directory.child("artifacts") as artifacts:
                    if not _names(config) and not _names(artifacts):
                        return False
            return requires_intervention(directory, run)
    except (OSError, d.TrainingRunError):
        return True

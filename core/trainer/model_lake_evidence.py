"""Retain the committed inputs needed to replay Trainer scientific verification."""

from hashlib import sha256

from . import training_run as domain
from .evaluation import evaluation_members, validate_intent
from .training_output_broker import PUBLISHED_NAMES
from .training_scientific_results import read_verified_result
from .training_verified_output import VerifiedRunOutput
from .model_lake import ModelLakeError, _fail

MAX_LABEL_BYTES = 2 << 20
MAX_METRICS_BYTES = 524288
_RUN_FIELDS = ("scope_id", "store_id", "run_id", "created_at", "started_at", "finished_at",
               "state", "exit_code", "platform", "output_sha256", "request_sha256")


def _hash(value):
    return sha256(domain._canonical(value)).hexdigest()


def _fields(value, fields):
    if type(value) is not dict or set(value) != set(fields):
        _fail("evaluation_evidence_invalid")


class RetainedOutput(VerifiedRunOutput):
    """Supply verified result artifacts and the bounded population witness."""

    def __init__(self, proof, rows):
        super().__init__(None, rows)
        self.proof = proof

    def execution(self, run):
        return self.proof["execution"]

    def read(self, section, filename, *, limit):
        key = f"{section}/{filename}" if section else filename
        hex_value = self.proof["files"][key]
        if type(hex_value) is not str or len(hex_value) > limit * 2:
            _fail("evaluation_evidence_invalid")
        data = bytes.fromhex(hex_value)
        if data.hex() != hex_value:
            _fail("evaluation_evidence_invalid")
        if not (section == "inputs" and filename.endswith(".png")):
            if (len(data), sha256(data).hexdigest()) != self.rows[key]:
                _fail("evaluation_evidence_invalid")
        elif len(data) != 24 or self.rows[key][0] < len(data):
            _fail("evaluation_evidence_invalid")
        return data


def capture(run, output):
    execution = output.execution(run)
    members = evaluation_members(execution)
    sections = {
        "artifacts": ["summary.json", "metrics.jsonl"],
        "inputs": ["data.yaml", "validation.txt", *(f"{member}.txt" for member in members)],
        "": ["owner.json"],
    }
    files = {}
    labels_size = 0
    for section, names in sections.items():
        for name in names:
            key = f"{section}/{name}" if section else name
            if section:
                data = output.read(section, name, limit=MAX_LABEL_BYTES if section == "inputs" else MAX_METRICS_BYTES)
            else:
                from . import training_workspace
                data = training_workspace._read(output.directory, name, 8192)
            if section == "inputs":
                labels_size += len(data)
                if labels_size > MAX_LABEL_BYTES:
                    _fail("evidence_capacity")
            files[key] = data.hex()
    if execution["evaluation"].get("pixel_mode") == "per_class":
        for member in members:
            name = f"{member}.png"
            data = output.read("inputs", name, limit=48 << 20)
            files[f"inputs/{name}"] = data[:24].hex()
    lifecycle = {key: run[key] for key in _RUN_FIELDS[:7]} | {
        "exit_code": run["launch"]["process_exit"]["exit_code"],
        "platform": run["launch"]["worker_identity"]["platform"],
        "output_sha256": run["result"]["output_sha256"], "request_sha256": run["result"]["request_sha256"],
    }
    return {"schema_version": 1, "run": lifecycle, "execution": execution, "files": files,
            "inventory": [[name, size, digest] for name, (size, digest) in output.rows.items()]}


def replay(proof, source, version_id, scope, evidence_id):
    try:
        return _replay(proof, source, version_id, scope, evidence_id)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ModelLakeError("evaluation_evidence_invalid") from error


def replay_intake(proof, row, scope, evidence_id):
    """Replay an intake evaluation against immutable custody, without a fictitious source run."""
    from .model_intake import validate, TENSOR_ORIGINS
    from .training_initialization import describe_tensor
    from .class_map_identity import class_map_digest
    from .model_lake_registry import _SOFTWARE

    try:
        validate(scope, row)
        if row["origin"]["kind"] not in TENSOR_ORIGINS:
            _fail("evaluation_evidence_invalid")
        execution, lifecycle = proof["execution"], proof["run"]
        plan = execution["plan"]
        domain._uuid(lifecycle["store_id"])
        data = proof["files"]["inputs/data.yaml"]
        if type(data) is not str or len(data) > 2 * MAX_LABEL_BYTES:
            _fail("evaluation_evidence_invalid")
        labels = domain._decode(bytes.fromhex(data))["names"]
        if (type(labels) is not list or not 1 <= len(labels) <= 1000
                or class_map_digest(labels) != plan["split_plan"]["class_map_digest"]):
            _fail("evaluation_evidence_invalid")
        descriptor = describe_tensor(scope, row, plan["model_identity"]["model_digest"],
                                     plan["split_plan"]["class_map_digest"], "evaluate")
        if plan.get("initialization") != descriptor:
            _fail("evaluation_evidence_invalid")
        software = execution["software"]
        _fields(software, _SOFTWARE)
        if any(software[key] != descriptor[key] for key in ("ultralytics_version", "torch_version")):
            _fail("evaluation_evidence_invalid")
        # Evaluation context only; none of these facts imply a source training
        # run or original training population. The actual run/store ownership
        # is checked by capture_intake before the proof is persisted.
        context = {"store_id": lifecycle["store_id"], "plan": plan, "software": software,
                   "classes": labels, "bytes": row["bytes"], "sha256": row["sha256"]}
        return _replay(proof, context, row["id"], scope, evidence_id, intake=True)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise ModelLakeError("evaluation_evidence_invalid") from error


def capture_intake(project, run_id, row):
    """Only capture an actual, verified terminal run in the current project."""
    from .training_run_store import TrainingRunStore
    from .training_verified_output import open_verified_output
    from .model_lake_science import _projection

    store = TrainingRunStore.open(project=project)
    run = store.get(run_id).to_dict()
    if (run.get("evaluation") or {}).get("intake_id") != row["id"]:
        _fail("evaluation_checkpoint_mismatch")
    with open_verified_output(store, run) as output:
        proof = capture(run, output)
        result = replay_intake(proof, row, project.scope_id, run["result"]["output_sha256"])
    return _projection(proof, result)


def verify_intake_evidence(entry, row, scope, evidence_id):
    from .model_lake_science import _projection
    from .model_lake import canonical_json

    if type(entry) is not dict or "proof" not in entry:
        _fail("evaluation_evidence_invalid")
    result = replay_intake(entry["proof"], row, scope, evidence_id)
    if canonical_json(_projection(entry["proof"], result)) != canonical_json(entry):
        _fail("evaluation_evidence_invalid")


def _replay(proof, source, version_id, scope, evidence_id, *, intake=False):
    _fields(proof, ("schema_version", "run", "execution", "files", "inventory"))
    if type(proof["schema_version"]) is not int or proof["schema_version"] != 1:
        _fail("evaluation_evidence_invalid")
    run, execution, files, rows = (proof[key] for key in ("run", "execution", "files", "inventory"))
    _fields(run, _RUN_FIELDS)
    domain._uuid(run["run_id"])
    for key in ("created_at", "started_at", "finished_at"):
        domain._timestamp(run[key])
    if not run["created_at"] <= run["started_at"] <= run["finished_at"]:
        _fail("evaluation_evidence_invalid")
    if (run["scope_id"] != scope or run["store_id"] != source["store_id"]
            or run["state"] != "SUCCEEDED" or type(run["exit_code"]) is not int or run["exit_code"] != 0
            or run["platform"] not in ("windows", "linux")
            or run["output_sha256"] != evidence_id or run["request_sha256"] != _hash(execution)
            or execution["plan"] != source["plan"]):
        _fail("evaluation_evidence_invalid")
    for key in ("publication_id", "manifest_sha256"):
        domain._sha(execution[key])
    software = execution["software"]
    _fields(software, source["software"])
    from .model_lake_registry import _VERSION_TAG

    if any((value is not None or key != "application_version") and
           (type(value) is not str or _VERSION_TAG.fullmatch(value) is None) for key, value in software.items()):
        _fail("evaluation_evidence_invalid")
    if any(software[key] != source["software"][key] for key in ("ultralytics_version", "torch_version")):
        _fail("evaluation_evidence_invalid")
    from .training_capacity import RESEARCH_RECIPES, SMOKE_RECIPE
    from .training_workspace import ArtifactPolicy
    from models.ultralytics.train.model_support import resolve_model_target
    from .training_plan import training_plan_from_dict

    schema = execution["schema_version"]
    fields = {"schema_version", "kind", "plan", "publication_id", "manifest_sha256", "model",
              "recipe", "recipe_profile", "files", "evaluation", "artifact_policy", "producer_staging", "software"}
    if schema == 3:
        fields.add("execution_profile")
    if "accelerator" in execution:
        fields.add("accelerator")
    if "cpu_policy" in execution:
        from .training_cpu_policy import validate as validate_cpu_policy

        # Historical strict requests can predate the policy. When recorded,
        # it belongs to the original request digest and the Linux CPU path.
        if schema != 1 or run["platform"] != "linux" or "accelerator" in execution:
            _fail("evaluation_evidence_invalid")
        validate_cpu_policy(execution["cpu_policy"])
        fields.add("cpu_policy")
    _fields(execution, fields)
    domain._integer(schema, 1, 3)
    if (execution["kind"] != domain.PROVIDER_KIND
            or execution["recipe_profile"] not in (SMOKE_RECIPE, *RESEARCH_RECIPES)
            or execution["recipe"] != source["plan"]["training_config"]):
        _fail("evaluation_evidence_invalid")
    plan = training_plan_from_dict(execution["plan"])
    target = resolve_model_target(plan.model_identity)
    if execution["model"] != {"resource_name": target.resource_name, "checkpoint_input": target.resource_name}:
        _fail("evaluation_evidence_invalid")
    staging = ArtifactPolicy.from_dict(execution["artifact_policy"])
    staging.validate_binding(execution)
    if staging.to_dict()["checkpoint_selection"] != "none":
        _fail("evaluation_evidence_invalid")
    from .training_producer_staging import StagingIntent

    producer = StagingIntent.from_dict(execution["producer_staging"])
    from .training_capacity import PRODUCTION_STAGING_INODES, production_envelope

    if (producer.capacity_bytes, producer.inode_limit) != (production_envelope(target.resource_name).staging,
                                                         PRODUCTION_STAGING_INODES):
        _fail("evaluation_evidence_invalid")
    if schema == 3:
        from .training_trusted_local import validate_request
        validate_request(execution, plan, historical=True)
    elif schema == 2:
        from .training_gpu import validate_request
        validate_request(execution, plan)
    elif run["platform"] != "linux" or "accelerator" in execution:
        _fail("evaluation_evidence_invalid")
    intent = execution["evaluation"]
    validate_intent(intent)
    if intent.get("ranking_version") == 1:
        from .training_initialization import validate_tensor_execution
        validate_tensor_execution(execution)
    if intake:
        if (intent["schema_version"] != 4 or intent.get("intake_id") != version_id
                or intent["checkpoint_bytes"] != source["bytes"] or intent["checkpoint_sha256"] != source["sha256"]):
            _fail("evaluation_evidence_invalid")
    elif ("intake_id" in intent or intent.get("model_version_id", version_id) != version_id or
            (intent["source_run_id"], intent["checkpoint_role"], intent["checkpoint_bytes"],
             intent["checkpoint_sha256"], intent["source_output_sha256"]) !=
            (source["run_id"], source["role"], source["bytes"], source["sha256"], source["output_sha256"])):
        _fail("evaluation_evidence_invalid")
    if type(rows) is not list or not 1 <= len(rows) <= 288 or _hash(rows) != evidence_id:
        _fail("evaluation_evidence_invalid")
    names = set()
    for name, size, digest in rows:
        if (type(name) is not str or not 1 <= len(name) <= 256 or name in names
                or type(size) is not int or not 0 <= size <= 512 << 20):
            _fail("evaluation_evidence_invalid")
        domain._sha(digest)
        names.add(name)
    artifacts = {name for name in names if name.startswith("artifacts/")}
    if artifacts != {"artifacts/" + PUBLISHED_NAMES[role] for role in ("summary", "metrics")}:
        _fail("evaluation_evidence_invalid")
    members = evaluation_members(execution)
    asset_names = {"data.yaml", "validation.txt", *(f"{member}.txt" for member in members)}
    image_names = {f"{member}.png" for member in members}
    pixel_images = image_names if intent.get("pixel_mode") == "per_class" else set()
    if type(files) is not dict or set(files) != {"owner.json", *artifacts,
            *("inputs/" + name for name in asset_names | pixel_images)}:
        _fail("evaluation_evidence_invalid")
    output = RetainedOutput(proof, rows)
    checks = {name: (size, digest) for name, size, digest in execution["files"]}
    if len(checks) != len(execution["files"]) or list(checks) != sorted(checks):
        _fail("evaluation_evidence_invalid")
    if pixel_images:
        from models.ultralytics.train.pixel_evaluation import preflight_pixels

        assets = {name: output.read("inputs", name, limit=MAX_LABEL_BYTES)
                  for name in {"data.yaml"} | pixel_images}
        if preflight_pixels(execution, assets) != intent["max_image_pixels"]:
            _fail("evaluation_evidence_invalid")
    if (not asset_names | image_names <= checks.keys()
            or checks.get(target.resource_name) != (source["bytes"], source["sha256"])
            or any(output.rows.get("inputs/" + name) != item for name, item in checks.items())):
        _fail("evaluation_evidence_invalid")
    if sum(output.rows["inputs/" + key][0] for key in asset_names) > MAX_LABEL_BYTES:
        _fail("evaluation_evidence_invalid")
    owner = domain._decode(output.read("", "owner.json", limit=8192))
    if any(owner[key] != run[key] for key in ("run_id", "scope_id", "store_id", "request_sha256")):
        _fail("evaluation_evidence_invalid")
    record = {**run, "plan": execution["plan"], "evaluation": intent,
              "launch": {"process_exit": {"exit_code": run["exit_code"]},
                         "worker_identity": {"platform": run["platform"]}},
              "result": {key: run[key] for key in ("request_sha256", "output_sha256")}}
    result = read_verified_result(record, output)
    if result["kind"] != "evaluation" or result["population"]["labels"] != source["classes"]:
        _fail("evaluation_evidence_invalid")
    return result

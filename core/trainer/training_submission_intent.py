"""Transport-independent validation for durable Trainer intent and admission facts."""

import re

from . import training_run as domain


STRICT = "strict-linux-cpu-v1"
TRUSTED = "trusted-local-v1"
_DEVICE = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z")
_MODEL = re.compile(r"[a-z0-9-]{1,61}\.pt\Z")
_MANAGED = re.compile(r"managed:[0-9a-f]{32}\.(?:pt|pth)\Z")


def _fail():
    domain._fail("submission_corrupt")


def _device(profile, device):
    if (profile not in (STRICT, TRUSTED) or type(device) is not str
            or device != "cpu" and (profile != TRUSTED or not _DEVICE.fullmatch(device))):
        _fail()


def validate_new_training_workload(intent):
    from .training_capacity import validate_expanded_configuration, validate_local_workload
    split = intent["split"]
    local=intent["workload"]=="local_research"
    if local:
        validate_local_workload(len(split["train_member_ids"])+len(split["validation_member_ids"]),intent["epochs"],intent["batch_size"],profile=intent["profile"])
    validate_expanded_configuration(model=intent["model"], settings=intent.get("research_settings"),
        batch=intent["batch_size"], epochs=intent["epochs"],
        images=len(split["train_member_ids"]) + len(split["validation_member_ids"]),
        profile=intent["profile"], accelerated=intent["device"] != "cpu",
        extended=intent["workload"] == "extended_research", local=local)
    if intent["workload"] == "extended_research":
        from .training_capacity import validate_extended_workload

        split = intent["split"]
        validate_extended_workload(len(split["train_member_ids"]) + len(split["validation_member_ids"]),
                                   intent["epochs"], profile=intent["profile"], accelerated=intent["device"] != "cpu")


def validate_intent(kind, intent):
    validate_recorded_intent(kind, intent)
    if kind == "training":
        validate_new_training_workload(intent)


def validate_recorded_intent(kind, intent):
    """Validate persisted facts under the contract that encoded them."""
    common = ("project_scope", "submission_id")
    if kind == "training":
        registered = type(intent) is dict and "registered_parent" in intent
        resumed = type(intent) is dict and "resume_source" in intent
        tensor = type(intent) is dict and "tensor_parent" in intent
        if sum((registered, resumed, tensor)) > 1:
            _fail()
        custom = type(intent) is dict and "research_settings" in intent
        metadata = tuple(key for key in ("experiment_name", "experiment_description", "prepare_only")
                         if type(intent) is dict and key in intent)
        domain._fields(intent, common + ("snapshot_id", "split", "model", "profile", "workload",
                                          "device", "resume_source" if resumed else "registered_parent" if registered else "tensor_parent" if tensor else "checkpoint_reference",
                                          "epochs", "batch_size", "training_seed")
                                          + (("research_settings",) if custom else ()) + metadata)
        for key, limit in (("experiment_name", 80), ("experiment_description", 500)):
            if key in intent:
                text = intent[key]
                if type(text) is not str or not text.strip() or len(text) > limit:
                    _fail()
        if "prepare_only" in intent and intent["prepare_only"] is not True:
            _fail()
        domain._sha(intent["snapshot_id"])
        if type(intent["model"]) is not str or not _MODEL.fullmatch(intent["model"]):
            _fail()
        if resumed:
            source = intent["resume_source"]
            hash_key = "source_recovery_sha256" if type(source) is dict and "source_recovery_sha256" in source else "source_output_sha256"
            expanded = type(source) is dict and any(key in source for key in ("source_partition_id", "target_partition_id"))
            fields = ("source_run_id", hash_key)
            if expanded:
                if hash_key != "source_output_sha256":
                    _fail()
                fields += ("source_partition_id", "target_partition_id")
            domain._fields(source, fields)
            if expanded:
                for key in ("source_partition_id", "target_partition_id"):
                    domain._sha(source[key])
                if source["source_partition_id"] == source["target_partition_id"]:
                    _fail()
            domain._uuid(source["source_run_id"])
            domain._sha(source[hash_key])
            if intent["workload"] != "local_research" or intent["profile"] != TRUSTED:
                _fail()
        elif tensor:
            from models.ultralytics.train.tensor_weights import admits_training
            item = intent["tensor_parent"]
            domain._fields(item, ("version_id", "sha256", "trust_acknowledged"))
            domain._sha(item["version_id"])
            domain._sha(item["sha256"])
            if (item["trust_acknowledged"] is not True or intent.get("prepare_only") is not True
                    or (intent["profile"], intent["device"]) != (TRUSTED, "cpu")
                    or not admits_training(intent["model"], intent["workload"], intent.get("research_settings"),
                                           intent["epochs"], intent["batch_size"])):
                _fail()
        elif registered:
            parent = intent["registered_parent"]
            domain._fields(parent, ("version_id", "role"))
            domain._sha(parent["version_id"])
            if parent["role"] not in ("best", "last"):
                _fail()
        elif type(intent["checkpoint_reference"]) is not str or not _MANAGED.fullmatch(intent["checkpoint_reference"]):
            _fail()
        from .training_capacity import EXTENDED_RESEARCH_EPOCHS, EXTENDED_RESEARCH_IMAGES, LOCAL_MAX_IMAGES, LOCAL_MAX_EPOCHS, LOCAL_MAX_BATCH

        extended = intent["workload"] == "extended_research"
        local=intent["workload"]=="local_research"
        if intent["workload"] not in ("smoke", "research", "extended_research","local_research") or local and intent["profile"]!=TRUSTED:
            _fail()
        if custom:
            from .training_research_settings import validate

            if intent["workload"] == "smoke":
                _fail()
            validate(intent["research_settings"])
            if intent["research_settings"]["schema_version"]==3 and not (local and intent["profile"]==TRUSTED and intent["device"]!="cpu"):
                _fail()
        if extended and (intent["profile"], intent["device"]) != (TRUSTED, "cpu"):
            _fail()
        domain._integer(intent["epochs"], 1, LOCAL_MAX_EPOCHS if local else EXTENDED_RESEARCH_EPOCHS if extended else 20)
        domain._integer(intent["batch_size"], 1, LOCAL_MAX_BATCH if local else 4)
        domain._integer(intent["training_seed"], 0, 2147483647)
        split = intent["split"]
        keys = ("train_member_ids", "validation_member_ids")
        domain._fields(split, ("kind", "policy_version", *keys))
        domain._integer(split["policy_version"], 1, 1)
        if split["kind"] != "explicit":
            _fail()
        members = set()
        for key in keys:
            ids = split[key]
            if type(ids) is not list or not 1 <= len(ids) <= (LOCAL_MAX_IMAGES-1 if local else EXTENDED_RESEARCH_IMAGES - 1 if extended else 95):
                _fail()
            for value in ids:
                domain._sha(value)
                if value in members:
                    _fail()
                members.add(value)
        if local and len(members)>LOCAL_MAX_IMAGES or extended and len(members) > EXTENDED_RESEARCH_IMAGES:
            _fail()
    elif kind == "evaluation" and type(intent) is dict and "preparation" in intent:
        from .evaluation import validate_settings

        fields = common + ("preparation", "profile", "device", "dataset", "settings")
        independent = intent.get("dataset") == "independent_test"
        if independent:
            fields += ("snapshot_id",)
        domain._fields(intent, fields)
        if independent:
            domain._sha(intent["snapshot_id"])
        prepared = intent["preparation"]
        validate_recorded_intent("training", prepared)
        if ("tensor_parent" not in prepared or prepared["project_scope"] != intent["project_scope"]
                or prepared["submission_id"] == intent["submission_id"]
                or intent["dataset"] not in ("training_validation", "independent_test")
                or (intent["profile"], intent["device"]) != (TRUSTED, "cpu")):
            _fail()
        settings = intent["settings"]
        validate_settings(settings)
        from models.ultralytics.train.rank_evidence import require_capacity
        # Held-out membership is verified and budgeted from its sealed snapshot
        # at request creation; it is not the prepared validation population.
        require_capacity(1 if independent else len(prepared["split"]["validation_member_ids"]),
                         settings["max_detections"],segmentation=prepared["model"].endswith("-seg.pt"))
        if "shape_metrics" in settings or "pixel_confidence_ppm" in settings:
            _fail()
    elif kind == "evaluation":
        from .evaluation import validate_settings

        domain._fields(intent, common + ("source_run_id", "checkpoint_role", "model_version_id", "dataset",
                                          "snapshot_id", "profile", "device", "settings"))
        domain._uuid(intent["source_run_id"])
        if intent["model_version_id"] is not None:
            domain._sha(intent["model_version_id"])
        if intent["checkpoint_role"] not in ("best", "last"):
            _fail()
        if intent["dataset"] == "independent_test":
            domain._sha(intent["snapshot_id"])
        elif intent["dataset"] != "training_validation" or intent["snapshot_id"] is not None:
            _fail()
        validate_settings(intent["settings"])
    elif kind == "retry":
        domain._fields(intent, common + ("source_run_id", "expected_revision"))
        domain._uuid(intent["source_run_id"])
        domain._integer(intent["expected_revision"], 1, 65535)
    else:
        _fail()
    domain._sha(intent["project_scope"])
    domain._uuid(intent["submission_id"])
    if kind != "retry":
        _device(intent["profile"], intent["device"])


def validate_admission(value):
    from .training_capacity import RESEARCH_RECIPES, SMOKE_RECIPE

    fields = ("schema_version", "profile", "device", "recipe", "manifest_sha256")
    if type(value) is dict and "cpu_policy" in value:
        from .training_cpu_policy import validate

        fields += ("cpu_policy",)
        validate(value["cpu_policy"])
    domain._fields(value, fields)
    domain._integer(value["schema_version"], 1, 1)
    _device(value["profile"], value["device"])
    domain._sha(value["manifest_sha256"])
    if value["recipe"] not in (SMOKE_RECIPE, *RESEARCH_RECIPES):
        _fail()


def admission_from_request(request, header, publication_id):
    from .training_capacity import SMOKE_RECIPE
    from .training_workspace import ExecutionRequest
    from models.ultralytics.train.model_support import resolve_model_target

    if type(request) is not ExecutionRequest:
        _fail()
    execution = request.to_dict()
    plan = domain._plan.training_plan_from_dict(header["plan"])
    target = resolve_model_target(plan.model_identity)
    if (request.sha256 != header["executor_identity"]["request_sha256"]
            or execution["plan"] != header["plan"] or execution["recipe"] != header["plan"]["training_config"]
            or execution["model"] != {"resource_name": target.resource_name, "checkpoint_input": target.resource_name}
            or execution["publication_id"] != publication_id or execution.get("evaluation") != header.get("evaluation")):
        _fail()
    profile = execution.get("execution_profile", STRICT)
    accelerator = execution.get("accelerator")
    result = {"schema_version": 1, "profile": profile, "device": accelerator["device_uuid"] if accelerator else "cpu",
              "recipe": execution.get("recipe_profile", SMOKE_RECIPE), "manifest_sha256": execution["manifest_sha256"]}
    if "cpu_policy" in execution:
        result["cpu_policy"] = execution["cpu_policy"]
    validate_admission(result)
    return result


def validate_plan_binding(kind, intent, header):
    from .training_capacity import EXTENDED_RESEARCH_RECIPE, RESEARCH_RECIPE, SMOKE_RECIPE, TRUSTED_RESEARCH_RECIPE, LOCAL_RESEARCH_RECIPE
    from .training_initialization import parent_of, validate_pinned_origin
    from .training_continuation import continuation_of, resume_selection
    from models.ultralytics.train import model_support

    if intent["project_scope"] != header["scope_id"]:
        _fail()
    admission = header.get("submission_admission")
    if admission and kind != "retry":
        if (intent["profile"], intent["device"]) != (admission["profile"], admission["device"]):
            _fail()
    external = kind == "evaluation" and "preparation" in intent
    if external:
        evaluation = header["evaluation"]
        prepared = intent["preparation"]
        selection = prepared["tensor_parent"]
        if (evaluation["schema_version"] != 4 or evaluation.get("ranking_version") != 1 or evaluation["intake_id"] != selection["version_id"]
                or evaluation["checkpoint_sha256"] != selection["sha256"]
                or any(intent[key] != evaluation[key] for key in ("dataset", "settings"))
                or intent.get("snapshot_id") != (evaluation.get("selection") or {}).get("snapshot_id")):
            _fail()
        intent = prepared
    if kind == "training" or external:
        plan = header["plan"]
        model = domain._plan.training_plan_from_dict(plan).model_identity
        resource = model_support.resolve_model_target(model).resource_name
        parent = parent_of(plan)
        selection = intent.get("registered_parent")
        continuation = continuation_of(plan)
        resume = intent.get("resume_source")
        if continuation is not None or resume is not None:
            if (continuation is None or resume is None or parent is not None or selection is not None
                    or continuation["project_scope"] != header["scope_id"]
                    or continuation["device"] != intent["device"]
                    or intent["profile"] != TRUSTED or intent["workload"] != "local_research"
                    or resume != resume_selection(continuation)):
                _fail()
        elif "tensor_parent" in intent:
            from .training_initialization import tensor_of
            source = tensor_of(plan)
            item = intent["tensor_parent"]
            if (not source or source["operation"] != ("evaluate" if external else "adapt") or source["project_scope"] != header["scope_id"]
                    or source["version_id"] != item["version_id"] or source["checkpoint_sha256"] != item["sha256"]):
                _fail()
        elif selection is None:
            if parent is not None:
                _fail()
            try:
                validate_pinned_origin(plan, resource)
            except domain.TrainingRunError:
                _fail()
        elif (parent is None or parent["project_scope"] != header["scope_id"]
              or any(selection[key] != parent[key] for key in ("version_id", "role"))):
            _fail()
        split = plan["split_plan"]
        requested = intent["split"]
        if (intent["snapshot_id"] != plan["snapshot_id"] or resource != intent["model"]
                or intent.get("research_settings") != plan.get("research_settings")
                or split["split_policy"] != {"kind": requested["kind"], "policy_version": requested["policy_version"]}
                or any(split[key] != sorted(requested[key]) for key in ("train_member_ids", "validation_member_ids"))
                or any(intent[key] != plan["training_config"][key] for key in ("epochs", "batch_size", "training_seed"))):
            _fail()
        recipe = (SMOKE_RECIPE if intent["workload"] == "smoke"
                  else LOCAL_RESEARCH_RECIPE if intent["workload"]=="local_research"
                  else EXTENDED_RESEARCH_RECIPE if intent["workload"] == "extended_research"
                  else TRUSTED_RESEARCH_RECIPE if intent["profile"] == TRUSTED else RESEARCH_RECIPE)
        if admission and admission["recipe"] != recipe:
            _fail()
    elif kind == "evaluation":
        evaluation = header["evaluation"]
        if (any(intent[key] != evaluation[key] for key in ("source_run_id", "checkpoint_role", "dataset", "settings"))
                or intent["model_version_id"] != evaluation.get("model_version_id")
                or intent["snapshot_id"] != (evaluation.get("selection") or {}).get("snapshot_id")):
            _fail()

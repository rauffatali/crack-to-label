"""Verified immutable native state and explicit dataset expansion commitments."""
import re

from . import training_run as d

KIND = "resume_training"
FORMAT = "ultralytics-native-v1"
_FIELDS = (
    "schema_version", "kind", "project_scope", "source_run_id", "source_store_id",
    "source_output_sha256", "source_request_sha256", "source_plan_digest",
    "publication_id", "manifest_sha256", "source_epoch", "snapshot_id", "split_plan_digest",
    "model_digest", "checkpoint_bytes", "checkpoint_sha256", "ultralytics_version",
    "torch_version", "platform", "device",
)


def continuation_of(plan):
    value = plan.get("initialization")
    return value if value is not None and value["kind"] == KIND else None


_EXPANSION_HASHES = ("source_partition_id", "target_partition_id", "target_snapshot_id",
                     "target_split_plan_digest", "source_test_snapshot_id", "target_test_snapshot_id")


def validate_expansion(value, source, plan):
    d._fields(value, (*_EXPANSION_HASHES, "added_train_count", "validation_count", "test_count"))
    for key in _EXPANSION_HASHES:
        d._sha(value[key])
    split = plan["split_plan"]
    d._integer(value["added_train_count"], 1, len(split["train_member_ids"]) - 1)
    d._integer(value["validation_count"], len(split["validation_member_ids"]), len(split["validation_member_ids"]))
    d._integer(value["test_count"], 1, 9998)
    if ("source_recovery_sha256" in source
            or source["snapshot_id"] == plan["snapshot_id"]
            or source["split_plan_digest"] == split["split_plan_digest"]
            or value["source_partition_id"] == value["target_partition_id"]
            or value["target_snapshot_id"] != plan["snapshot_id"]
            or value["target_split_plan_digest"] != split["split_plan_digest"]):
        d._fail("provider_preflight_failed")


def _sealed_population(snapshot, partition, roles):
    """Verify that reviewed identities actually describe the deeply read seal."""
    records = {row["id"]: row for row in partition["members"]}
    files = {item.relative_path: item for item in snapshot.manifest.files}
    members = {}
    for member in snapshot.manifest.members:
        key = member.stable_image_id
        row = records[key]
        image, annotation = files[member.image_path], files[member.annotation_path]
        if (row["image_sha256"], row["annotation_sha256"], row["raw_identity"], row["path"]) != (
                image.sha256, member.annotation_semantic_digest, member.expected_raw_identity,
                member.normalized_source_path):
            d._fail("provider_preflight_failed")
        members[key] = (member, image, annotation)
    if set(members) != {key for key, role in partition["proposal"]["assignments"].items() if role in roles}:
        d._fail("provider_preflight_failed")
    return members


def recorded_source_run(store, source):
    """Resolve immutable parent identity without reading historical model bytes."""
    from .training_interruption import eligible, latest, recovery_id
    run = store.get(source["source_run_id"]).to_dict()
    plan = run["plan"]
    prior = continuation_of(plan)
    offset = prior["source_epoch"] if prior else 0
    if (run["execution_kind"] != d.PROVIDER_KIND or "evaluation" in run
            or run["scope_id"] != source["project_scope"] or run["store_id"] != source["source_store_id"]
            or plan["plan_digest"] != source["source_plan_digest"]
            or plan["snapshot_id"] != source["snapshot_id"]
            or plan["split_plan"]["split_plan_digest"] != source["split_plan_digest"]
            or plan["model_identity"]["model_digest"] != source["model_digest"]
            or run["executor_identity"]["request_sha256"] != source["source_request_sha256"]
            or (run.get("submission") or {}).get("publication_id") != source["publication_id"]
            or (run.get("submission_admission") or {}).get("manifest_sha256") != source["manifest_sha256"]):
        d._fail("provider_preflight_failed")
    if "source_recovery_sha256" in source:
        if (not eligible(run) or recovery_id(run) != source["source_recovery_sha256"]
                or offset + latest(run)["phase_epoch"] != source["source_epoch"]
                or offset + plan["training_config"]["epochs"] != source["source_target_epoch"]):
            d._fail("provider_preflight_failed")
    elif (run["state"] != "SUCCEEDED" or run["result"]["output_sha256"] != source["source_output_sha256"]
            or offset + run["result"]["completed_epochs"] != source["source_epoch"]):
        d._fail("provider_preflight_failed")
    return run


def retained_partition_id(project, plan):
    """Carry a reviewed expansion's holdout across same-dataset phases."""
    from .training_run_store import TrainingRunStore
    store = None
    seen = set()
    while (source := continuation_of(plan)) is not None:
        if expansion := source.get("dataset_expansion"):
            return expansion["target_partition_id"]
        rid = source["source_run_id"]
        if rid in seen or len(seen) >= 500:
            d._fail("provider_preflight_failed")
        seen.add(rid)
        if store is None:
            store = TrainingRunStore.open(project=project)
        plan = recorded_source_run(store, source)["plan"]
    return None


def describe_expansion(project, original, target, *, source_partition_id, target_partition_id):
    """Require a strict train superset and byte-identical original/holdout members.

    Both partitions must already exist in the project and match their sealed
    splits. No live data, annotation or existing partition is changed here.
    Snapshot metadata can differ; the held-out members and their bytes cannot.
    """
    from . import dataset_split_plan, partition_store
    from .materialized_snapshot import load_materialized_snapshot
    from .paths import resolve_training_root

    d._sha(source_partition_id)
    d._sha(target_partition_id)
    try:
        if source_partition_id == target_partition_id:
            d._fail("provider_preflight_failed")
        partitions = {value["partition_id"]: value for value in partition_store.list_plans(project)}
        previous, expanded = partitions[source_partition_id], partitions[target_partition_id]
        pinned = retained_partition_id(project, original)
        if pinned is not None and pinned != source_partition_id:
            d._fail("provider_preflight_failed")
        root = resolve_training_root(project=project)
        populations = []
        test_populations = []
        for plan, partition in ((original, previous), (target, expanded)):
            owned_split = dataset_split_plan.dataset_split_plan_from_dict(plan["split_plan"])
            split = owned_split.to_dict()
            if (plan["snapshot_id"] != partition["training_snapshot_id"]
                    or split["snapshot_id"] != plan["snapshot_id"]):
                d._fail("provider_preflight_failed")
            assignments = partition["proposal"]["assignments"]
            for role, field in (("train", "train_member_ids"), ("validation", "validation_member_ids")):
                if set(split[field]) != {key for key, assigned in assignments.items() if assigned == role}:
                    d._fail("provider_preflight_failed")
            snapshot = load_materialized_snapshot(root, plan["snapshot_id"])
            dataset_split_plan.validate_dataset_split_plan(owned_split, snapshot)
            heldout = load_materialized_snapshot(root, partition["test_snapshot_id"])
            if (snapshot.manifest.class_map_digest != split["class_map_digest"]
                    or heldout.manifest.class_map_digest != split["class_map_digest"]):
                d._fail("provider_preflight_failed")
            populations.append(_sealed_population(snapshot, partition, {"train", "validation"}))
            test_populations.append(_sealed_population(heldout, partition, {"test"}))
            # Reapply permanent reservations, including exact-content aliases.
            partition_store.assert_training_allowed(project, snapshot, assignments)
        old_split, new_split = original["split_plan"], target["split_plan"]
        old_train, new_train = set(old_split["train_member_ids"]), set(new_split["train_member_ids"])
        old_members, new_members = populations
        old_test, new_test = test_populations
        if (not old_train < new_train or old_split["class_map_digest"] != new_split["class_map_digest"]
                or old_split["validation_member_ids"] != new_split["validation_member_ids"]
                or any(new_members.get(key) != evidence for key, evidence in old_members.items())
                or old_test != new_test or not old_test):
            d._fail("provider_preflight_failed")
        # An alias of an already used image is not a genuinely new training sample.
        previous_hashes = {evidence[1].sha256 for evidence in (*old_members.values(), *old_test.values())}
        if any(new_members[key][1].sha256 in previous_hashes for key in new_train - old_train):
            d._fail("provider_preflight_failed")
        return {"source_partition_id": source_partition_id, "target_partition_id": target_partition_id,
                "target_snapshot_id": target["snapshot_id"], "target_split_plan_digest": new_split["split_plan_digest"],
                "source_test_snapshot_id": previous["test_snapshot_id"], "target_test_snapshot_id": expanded["test_snapshot_id"],
                "added_train_count": len(new_train - old_train),
                "validation_count": len(new_split["validation_member_ids"]), "test_count": len(old_test)}
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        d._fail("provider_preflight_failed")


def resume_selection(source):
    """Project the exact request selection, without exposing native state."""
    value = {key: source[key] for key in ("source_run_id", "source_output_sha256", "source_recovery_sha256")
             if key in source}
    if expansion := source.get("dataset_expansion"):
        value.update({key: expansion[key] for key in ("source_partition_id", "target_partition_id")})
    return value


def publication_matches(source, execution):
    same = tuple(execution[key] == source[key] for key in ("publication_id", "manifest_sha256"))
    # The new publication's provenance and bytes are checked by the normal
    # execution adapter; it cannot reuse the source population's commitment.
    return same == ((False, False) if "dataset_expansion" in source else (True, True))


def validate(value, plan):
    interrupted = type(value) is dict and "source_recovery_sha256" in value
    source_hash = "source_recovery_sha256" if interrupted else "source_output_sha256"
    fields = tuple(source_hash if key == "source_output_sha256" else key for key in _FIELDS)
    if interrupted:
        fields += ("source_target_epoch",)
    expanded = type(value) is dict and "dataset_expansion" in value
    if expanded:
        fields += ("dataset_expansion",)
    d._fields(value, fields)
    d._integer(value["schema_version"], 1, 1)
    for key in ("project_scope", source_hash, "source_request_sha256",
                "source_plan_digest", "publication_id", "manifest_sha256", "snapshot_id",
                "split_plan_digest", "model_digest", "checkpoint_sha256"):
        d._sha(value[key])
    for key in ("source_run_id", "source_store_id"):
        d._uuid(value[key])
    from .training_capacity import LOCAL_MAX_EPOCHS
    from .training_workspace import RESUME_ARTIFACT_ROLE
    d._integer(value["source_epoch"], 1, LOCAL_MAX_EPOCHS - plan["training_config"]["epochs"])
    if interrupted:
        target = value["source_epoch"] + plan["training_config"]["epochs"]
        d._integer(value["source_target_epoch"], target, target)
    d._integer(value["checkpoint_bytes"], 1, RESUME_ARTIFACT_ROLE[2])
    checkpoint = plan["checkpoint_identity"]
    if (value["kind"] != KIND or value["platform"] not in ("windows", "linux")
            or type(value["device"]) is not str
            or not re.fullmatch(r"cpu|GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", value["device"])
            or value["ultralytics_version"] != "8.4.2" or value["torch_version"] != "2.8.0+cu126"
            or (value["checkpoint_bytes"], value["checkpoint_sha256"]) != (checkpoint["byte_count"], checkpoint["sha256"])
            or (not expanded and (value["snapshot_id"] != plan["snapshot_id"]
                or value["split_plan_digest"] != plan["split_plan"]["split_plan_digest"]))
            or value["model_digest"] != plan["model_identity"]["model_digest"]):
        d._fail("provider_preflight_failed")
    if expanded:
        validate_expansion(value["dataset_expansion"], value, plan)


def validate_output(source, evidence, epochs):
    if source is None:
        if evidence is not None:
            d._fail("provider_output_invalid")
        return
    expanded = "dataset_expansion" in source
    d._fields(evidence, ("source_checkpoint_sha256", "source_epoch", "target_epoch",
                         "optimizer_entries_restored", "ema_updates_restored", "scaler_restored",
                         "scheduler_policy") + (("dataset_policy", "best_fitness_policy") if expanded else ()))
    if expanded and (evidence["dataset_policy"] != "expanded_train_frozen_holdout"
                     or evidence["best_fitness_policy"] != "reset_for_expanded_phase"):
        d._fail("provider_output_invalid")
    d._integer(evidence["optimizer_entries_restored"], 1, 100000)
    d._integer(evidence["ema_updates_restored"], 1, 2**31 - 1)
    if (type(evidence["source_epoch"]) is not int or type(evidence["target_epoch"]) is not int
            or evidence["source_epoch"] != source["source_epoch"]
            or evidence["target_epoch"] != source["source_epoch"] + epochs
            or evidence["source_checkpoint_sha256"] != source["checkpoint_sha256"]
            or evidence["scaler_restored"] is not True
            or evidence["scheduler_policy"] != "reconstructed_for_total_epochs"):
        d._fail("provider_output_invalid")


def capture_source(project, run_id, output_sha256=None, *, recovery_sha256=None, contents=False):
    """Read only a committed, retained native state through full output custody."""
    if recovery_sha256 is not None:
        if output_sha256 is not None:
            d._fail("provider_preflight_failed")
        return capture_interrupted_source(project, run_id, recovery_sha256, contents=contents)
    from .training_run_store import TrainingRunStore
    from .training_verified_output import open_verified_output
    from .training_scientific_results import read_verified_result
    from .training_capacity import LOCAL_RESEARCH_RECIPE, production_envelope

    d._uuid(run_id)
    d._sha(output_sha256)
    store = TrainingRunStore.open(project=project)
    run = store.get(run_id).to_dict()
    if (run["state"] != "SUCCEEDED" or "evaluation" in run
            or run["execution_kind"] != d.PROVIDER_KIND
            or run["result"]["output_sha256"] != output_sha256):
        d._fail("provider_preflight_failed")
    with open_verified_output(store, run) as output:
        execution = output.execution(run)
        if (execution is None or execution.get("artifact_policy", {}).get("schema_version") != 5
                or execution.get("recipe_profile") != LOCAL_RESEARCH_RECIPE
                or execution.get("execution_profile") != "trusted-local-v1"):
            d._fail("provider_preflight_failed")
        scientific = read_verified_result(run, output)
        state = scientific.get("resume_state")
        if (not state or state.get("availability") == "reclaimed" or state["format"] != FORMAT):
            d._fail("provider_preflight_failed")
        plan = run["plan"]
        software = execution["software"]
        limit = production_envelope(execution["model"]["resource_name"]).file
        d._integer(state["bytes"], 1, limit)
        descriptor = {
            "schema_version": 1, "kind": KIND, "project_scope": run["scope_id"],
            "source_run_id": run_id, "source_store_id": run["store_id"],
            "source_output_sha256": output_sha256, "source_request_sha256": run["result"]["request_sha256"],
            "source_plan_digest": plan["plan_digest"], "publication_id": execution["publication_id"],
            "manifest_sha256": execution["manifest_sha256"], "source_epoch": state["epoch"],
            "snapshot_id": plan["snapshot_id"], "split_plan_digest": plan["split_plan"]["split_plan_digest"],
            "model_digest": plan["model_identity"]["model_digest"],
            "checkpoint_bytes": state["bytes"], "checkpoint_sha256": state["sha256"],
            "ultralytics_version": software["ultralytics_version"], "torch_version": software["torch_version"],
            "platform": run["launch"]["worker_identity"]["platform"],
            "device": execution.get("accelerator", {}).get("device_uuid", "cpu"),
        }
        raw = output.read("artifacts", "resume.pt", limit=limit) if contents else None
        return descriptor, plan, raw


def capture_interrupted_source(project, run_id, recovery_sha256, *, contents=False):
    """Never promote a failed/interrupted run or adopt an unowned native worker."""
    from .training_run_store import TrainingRunStore
    from .training_history_archive import assert_retained
    from .training_verified_output import verify_workspace_owner
    from .training_workspace import broker_requires_intervention
    from .training_interruption import eligible, latest, read_checkpoint, recovery_id
    from .training_capacity import production_envelope
    from . import training_runtime as runtime
    from models.ultralytics.train.model_support import resolve_model_target

    d._uuid(run_id)
    d._sha(recovery_sha256)
    # Runtime and broker verification consume a noncreating, authorized store context.
    store = TrainingRunStore.open(project=project, writable=True)
    assert_retained(store, run_id=run_id)
    record = store.get(run_id)
    run = record.to_dict()
    if not eligible(run) or recovery_id(run) != recovery_sha256:
        d._fail("provider_preflight_failed")
    runtime._verify_runtime(store, run_id, nonce=run["launch"]["nonce"])
    if run["launch"].get("recovery_cessation") is not None and run["launch"]["recovery_watch"]["method"] == "windows_job":
        from .training_recovery_watch import observe
        if not observe(store, record):
            d._fail("ownership_unverified")
    if broker_requires_intervention(store, record, allow_empty=True):
        d._fail("ownership_unverified")
    plan = run["plan"]
    model = resolve_model_target(d._plan.training_plan_from_dict(plan).model_identity)
    limit = production_envelope(model.resource_name).file
    fact = latest(run)
    prior = continuation_of(plan)
    offset = prior["source_epoch"] if prior else 0
    epoch = offset + fact["phase_epoch"]
    target = offset + plan["training_config"]["epochs"]
    admission = run["submission_admission"]
    with runtime._pin(runtime._store(store)) as root, root.child("work") as work, work.child(run_id) as directory:
        verify_workspace_owner(directory, run)
        with directory.child("cache") as cache:
            raw = read_checkpoint(cache, fact, limit=limit, contents=contents)
    if store.get(run_id) != record:
        d._fail("run_conflict")
    descriptor = {
        "schema_version": 1, "kind": KIND, "project_scope": run["scope_id"],
        "source_run_id": run_id, "source_store_id": run["store_id"],
        "source_recovery_sha256": recovery_sha256,
        "source_request_sha256": run["executor_identity"]["request_sha256"],
        "source_plan_digest": plan["plan_digest"], "publication_id": run["submission"]["publication_id"],
        "manifest_sha256": admission["manifest_sha256"], "source_epoch": epoch, "source_target_epoch": target,
        "snapshot_id": plan["snapshot_id"], "split_plan_digest": plan["split_plan"]["split_plan_digest"],
        "model_digest": plan["model_identity"]["model_digest"],
        "checkpoint_bytes": fact["bytes"], "checkpoint_sha256": fact["sha256"],
        "ultralytics_version": "8.4.2", "torch_version": "2.8.0+cu126",
        "platform": run["launch"]["worker_identity"]["platform"], "device": admission["device"],
    }
    return descriptor, plan, raw


def validate_source(project, execution):
    """Re-resolve the source at supervisor admission, not from a cached UI projection."""
    import sys
    plan = execution["plan"]
    source = continuation_of(plan)
    if source is None or "evaluation" in execution:
        d._fail("provider_preflight_failed")
    if "source_recovery_sha256" in source:
        actual, original, _ = capture_source(project, source["source_run_id"], recovery_sha256=source["source_recovery_sha256"])
    else:
        actual, original, _ = capture_source(project, source["source_run_id"], source["source_output_sha256"])
    expansion = source.get("dataset_expansion")
    if expansion is not None:
        actual["dataset_expansion"] = describe_expansion(project, original, plan,
            source_partition_id=expansion["source_partition_id"], target_partition_id=expansion["target_partition_id"])
    if (actual != source or source["project_scope"] != project.scope_id
            or source["platform"] != ("windows" if sys.platform == "win32" else sys.platform)
            or source["device"] != execution.get("accelerator", {}).get("device_uuid", "cpu")
            or any(execution.get("software", {}).get(key) != source[key]
                   for key in ("ultralytics_version", "torch_version"))
            or not publication_matches(source, execution)
            or (expansion is None and any(plan[key] != original[key] for key in ("snapshot_id", "split_plan")))
            or any(plan.get(key) != original.get(key) for key in
                   ("model_identity", "task_identity", "adapter_identity", "geometry_policy", "research_settings"))
            or {key: value for key, value in plan["training_config"].items() if key != "epochs"}
               != {key: value for key, value in original["training_config"].items() if key != "epochs"}):
        d._fail("provider_preflight_failed")

"""Verified continuation setup and immutable phase-history projections.

These are read-only controls. Actual preparation and supervisor admission
independently revalidate the selected checkpoint and population.
"""
import sys

from core.trainer import training_run as d
from core.trainer.training_continuation import capture_source, continuation_of, resume_selection
from core.trainer.training_history_archive import assert_retained
from core.trainer.training_run_store import TrainingRunStore
from core.trainer.training_interruption import eligible, latest, recovery_id
from core.trainer.training_capacity import LOCAL_MAX_EPOCHS
from models.ultralytics.train.model_support import resolve_model_target


def _split(plan):
    value = plan["split_plan"]
    return {"kind": "explicit", "policy_version": 1,
            "train_member_ids": value["train_member_ids"], "validation_member_ids": value["validation_member_ids"]}


def expansion_options(project, plan):
    """List potential compatible frozen partitions without repeatedly hashing images.

    Membership filtering is advisory; describe_expansion deeply revalidates
    both seals, original annotations, class maps and holdout at preparation.
    """
    from core.trainer.partition_store import list_plans
    from core.trainer.training_continuation import retained_partition_id

    original = _split(plan)
    train, validation = set(original["train_member_ids"]), set(original["validation_member_ids"])
    partitions = list_plans(project)
    pinned = retained_partition_id(project, plan)
    def members(partition, role):
        return {key for key, assigned in partition["proposal"]["assignments"].items() if assigned == role}
    sources = [item for item in partitions if item["training_snapshot_id"] == plan["snapshot_id"]
               and (pinned is None or item["partition_id"] == pinned)
               and members(item, "train") == train and members(item, "validation") == validation]
    options = []
    for previous in sources:
        test = members(previous, "test")
        if not test:
            continue
        for target in partitions:
            new_train = members(target, "train")
            if (target["training_snapshot_id"] == plan["snapshot_id"] or not train < new_train
                    or members(target, "validation") != validation or members(target, "test") != test):
                continue
            options.append({"source_partition_id": previous["partition_id"],
                            "target_partition_id": target["partition_id"],
                            "snapshot_id": target["training_snapshot_id"],
                            "split": {"kind": "explicit", "policy_version": 1,
                                      "train_member_ids": sorted(new_train),
                                      "validation_member_ids": sorted(validation)},
                            "added_train_count": len(new_train - train), "test_count": len(test)})
            # At most one option per source/target pair, bounded by partition
            # storage. Avoid returning unbounded member-list products.
            if len(options) == 32:
                return options
    return options


def read_options(project, run_id):
    store = TrainingRunStore.open(project=project)
    assert_retained(store, run_id=run_id)
    run = store.get(run_id).to_dict()
    if run["execution_kind"] != d.PROVIDER_KIND or "evaluation" in run:
        d._fail("provider_preflight_failed")
    if run["state"] == "SUCCEEDED":
        descriptor, plan, _ = capture_source(project, run_id, run["result"]["output_sha256"])
    elif eligible(run):
        descriptor, plan, _ = capture_source(project, run_id, recovery_sha256=recovery_id(run))
    else:
        d._fail("provider_preflight_failed")
    if descriptor["platform"] != ("windows" if sys.platform == "win32" else sys.platform):
        d._fail("provider_preflight_failed")
    # Use the exact recorded plan and device, not browser-supplied defaults.
    target = resolve_model_target(d._plan.training_plan_from_dict(plan).model_identity)
    config = {"model": target.resource_name, "profile": "trusted-local-v1",
              "device": descriptor["device"], "workload": "local_research",
              **{key: plan["training_config"][key] for key in ("batch_size", "training_seed")}}
    if "research_settings" in plan:
        config["research_settings"] = plan["research_settings"]
    name = None
    if commitment := run.get("submission"):
        from core.trainer import training_submission_store as receipts
        record, associated = receipts.get(store, commitment["submission_id"])
        if record is not None and associated is not None and associated.run_id == run_id:
            name = record["intent"].get("experiment_name")
    remaining = descriptor.get("source_target_epoch", LOCAL_MAX_EPOCHS) - descriptor["source_epoch"]
    if remaining < 1:
        d._fail("provider_preflight_failed")
    # The source descriptor contains no paths, secrets, or native pickle data.
    return {"project_scope": project.scope_id, "run_id": run_id, "source": descriptor,
            "experiment_name": name, "configuration": config,
            "original": {"snapshot_id": plan["snapshot_id"], "split": _split(plan)},
            "max_additional_epochs": remaining,
            "expansions": [] if "source_recovery_sha256" in descriptor else expansion_options(project, plan)}


def read_lineage(project, run_id):
    """Return cumulative epoch ranges from committed parent identities only.

    Interrupted source phases end at the child's committed recovery epoch,
    not the last reported progress or the original planned target.
    """
    from core.trainer.training_continuation import recorded_source_run
    store = TrainingRunStore.open(project=project)
    assert_retained(store, run_id=run_id)
    run = store.get(run_id).to_dict()
    if run["state"] != "SUCCEEDED" or run["execution_kind"] != d.PROVIDER_KIND or "evaluation" in run:
        d._fail("provider_preflight_failed")
    end = run["progress"]["completed"] + ((continuation_of(run["plan"]) or {}).get("source_epoch", 0))
    phases = []
    seen = set()
    while True:
        rid = run["run_id"]
        if rid in seen or len(phases) >= LOCAL_MAX_EPOCHS:
            d._fail("provider_preflight_failed")
        seen.add(rid)
        plan = run["plan"]
        source = continuation_of(plan)
        offset = source["source_epoch"] if source else 0
        if end <= offset:
            d._fail("provider_preflight_failed")
        phases.append({"run_id": rid, "state": run["state"],
                       "mode": "initial" if source is None else "expanded" if "dataset_expansion" in source
                               else "recovery" if "source_recovery_sha256" in source else "same_dataset",
                       "from_epoch": offset + 1, "to_epoch": end,
                       "snapshot_id": plan["snapshot_id"],
                       "train_count": len(plan["split_plan"]["train_member_ids"]),
                       "validation_count": len(plan["split_plan"]["validation_member_ids"]),
                       "output_sha256": (run.get("result") or {}).get("output_sha256")})
        if source is None:
            break
        end = source["source_epoch"]
        run = recorded_source_run(store, source)
    return {"project_scope": project.scope_id, "run_id": run_id, "phases": list(reversed(phases))}

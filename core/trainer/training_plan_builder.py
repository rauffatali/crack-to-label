"""Fresh sealed-snapshot admission for inert training intent; never prepares or executes it."""

from pathlib import Path as _Path

from core.trainer import dataset_split_plan as _split
from core.trainer import training_plan as _plan


__all__ = ["create_training_plan", "revalidate_training_plan"]


def _admit(root, owned, wire):
    root_type = type(root)
    if root_type is not str and root_type is not type(_Path()):
        _plan._fail("training_plan_locator_invalid")
    from core.trainer.materialized_snapshot import MaterializationError, load_materialized_snapshot

    try:
        snapshot = load_materialized_snapshot(root, wire["snapshot_id"])
    except MaterializationError as exc:
        _plan._fail("training_plan_snapshot_not_found" if exc.code == "snapshot_not_found" else
                    "training_plan_locator_invalid" if exc.code == "unsafe_path" else
                    "training_plan_snapshot_invalid")
    if snapshot.manifest.snapshot_id != wire["snapshot_id"]:
        _plan._fail("training_plan_snapshot_mismatch")
    try:
        _split.validate_dataset_split_plan(owned["split_plan"], snapshot)
    except _split.DatasetSplitPlanError:
        _plan._fail("training_plan_split_mismatch")
    if any(item.relative_path == "composition.json" for item in snapshot.manifest.files):
        from .composition_snapshot import matches_training_binding, read_receipt
        if not matches_training_binding(read_receipt(snapshot), wire):
            _plan._fail("training_plan_snapshot_mismatch")
    return _plan._make(owned, wire), snapshot


def create_training_plan(*, root, snapshot_id, split_plan, checkpoint_identity, model_identity,
                         task_identity, adapter_identity, training_config, geometry_policy,
                         initialization=None, research_settings=None, exclude_held_out=False, partition_project=None) -> _plan.TrainingPlan:
    owned, wire = _plan._validate_intent({
        "schema_version": _plan.TRAINING_PLAN_SCHEMA_VERSION, "snapshot_id": snapshot_id,
        "split_plan": split_plan, "checkpoint_identity": checkpoint_identity,
        "model_identity": model_identity, "task_identity": task_identity,
        "adapter_identity": adapter_identity, "training_config": training_config,
        "geometry_policy": geometry_policy,
        **({"initialization": initialization} if initialization is not None else {}),
        **({"research_settings": research_settings} if research_settings is not None else {}),
    }, nominal=True)
    plan, snapshot = _admit(root, owned, wire)
    if exclude_held_out:
        from .held_out import assert_training_members
        assert_training_members(snapshot.spec.members)
    if partition_project is not None:
        from .partition_store import assert_training_allowed
        roles={key:role for role,field in (("train","train_member_ids"),("validation","validation_member_ids")) for key in wire["split_plan"][field]}
        assert_training_allowed(partition_project,snapshot,roles)
    return plan


def revalidate_training_plan(plan, *, root) -> _plan.TrainingPlan:
    return _revalidate_with_snapshot(plan, root=root)[0]


def _revalidate_with_snapshot(plan, *, root):
    owned, wire = _plan._validated_value(plan)
    return _admit(root, owned, wire)

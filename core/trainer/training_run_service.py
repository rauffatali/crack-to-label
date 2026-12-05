"""Fresh sealed-plan admission into a registered project's inert run registry."""

from core.trainer import training_plan as plan_owner
from core.trainer import training_plan_builder
from core.trainer import training_run as domain
from core.trainer.training_run_store import TrainingRunStore


def create_training_run(plan, *, store):
    if type(store) is not TrainingRunStore:
        domain._fail()
    plan_owner.validate_training_plan_value(plan)
    if not store._writable:
        domain._fail("run_store_read_only")
    from core.trainer import training_run_paths
    root = training_run_paths._root(store._project)
    training_run_paths._verify(store._project, root, store._marker)
    try:
        fresh = training_plan_builder.revalidate_training_plan(plan, root=root.parent.parent)
    except plan_owner.TrainingPlanError:
        domain._fail("plan_revalidation_failed")
    return store._create(fresh)


def create_provider_training_run(plan, *, store, request_sha256, evaluation=None,
                                 submission_id=None, publication_id=None, execution_request=None):
    """Admit a sealed plan with an immutable private request commitment."""
    if type(store) is not TrainingRunStore or not store._writable:
        domain._fail("run_store_read_only")
    domain._sha(request_sha256)
    plan_owner.validate_training_plan_value(plan)
    from core.trainer import training_run_paths
    root = training_run_paths._root(store._project)
    training_run_paths._verify(store._project, root, store._marker)
    fresh = training_plan_builder.revalidate_training_plan(plan, root=root.parent.parent)
    if fresh.to_dict() != plan.to_dict():
        domain._fail("plan_revalidation_failed")
    return store._create(fresh, request_sha256=request_sha256, evaluation=evaluation,
                         submission_id=submission_id, publication_id=publication_id, execution_request=execution_request)

"""Bind the existing Annotator, Trainer and Model Lake authorities to a cycle."""

from collections import Counter
from itertools import islice

from core.storage import ApplicationStorage, StorageError
from core.storage.paths import directory_identity
from core.trainer import adaptation, human_loop as loop
from core.trainer.dataset_composition import CompositionError
from core.trainer.held_out import is_held_out
from core.trainer.model_catalog import MAX_PROJECTS
from core.trainer.model_lake import ModelLake
from core.trainer.model_lake_metrics import catalog as metric_catalog
from core.trainer.readiness import dataset_lifecycle_lock
from core.trainer.storage_resources import _run_state
from core.trainer.training_initialization import parent_of

from .annotation_feedback import read_state


def capture_cycle(config):
    scope = config.get("model_lake_scope")
    if not scope or config.get("model_lake_preview"):
        return None
    project = ApplicationStorage.open().open_project(scope)
    state = ModelLake(project).snapshot()
    cycle = loop.current(state)
    if (cycle and "preparation" not in cycle and state["active"] == cycle["baseline_id"]
            and config.get("model_version_id") == cycle["baseline_id"]
            and config.get("checkpoint_sha256") == state["versions"][cycle["baseline_id"]]["source"]["sha256"]
            and config.get("destination_scope") in cycle["scopes"]):
        return cycle["id"]
    return None


def catalog(app):
    projects = {}
    directory = app.root / "projects" / "v1"
    directory_identity(directory)
    for path in sorted(islice(directory.iterdir(), MAX_PROJECTS)):
        if len(path.name) != 64 or any(char not in "0123456789abcdef" for char in path.name):
            continue
        try:
            project = app.open_project(path.name)
            directory_identity(project.project_root)
        except (StorageError, ValueError, OSError):
            continue
        projects[project.scope_id] = project
    return projects


def partitions(project):
    return adaptation.partition_store.list_plans(project)


def _unreserved(paths, plans):
    reserved = {row["path"] for plan in plans for row in plan["members"]
                if plan["proposal"]["assignments"][row["id"]] in {"test", "excluded"}}
    return (path for path in paths if path not in reserved and not is_held_out(path))


def _summarize(project, cycle, baseline, scope, plans, live):
    if live is not None:
        paths, labels = live
        return loop.feedback_counts(project, _unreserved(paths, plans), labels, cycle, baseline, scope)
    if not plans:
        return None
    # Other projects only contribute coverage from reviewed populations,
    # since their live Annotator class maps are not open.
    by_path = set()
    outcomes = Counter()
    totals = Counter()
    snapshots = [(adaptation._snapshot(project, plan["population_snapshot_id"]), plan) for plan in plans]
    for frozen, plan in sorted(snapshots, key=lambda row: row[0].spec.created_at, reverse=True):
        selected = set(_unreserved((row["path"] for row in plan["members"]), plans)) - by_path
        by_path.update(selected)
        labels = [row.label for row in frozen.spec.class_map]
        result = loop.feedback_counts(project, sorted(selected), labels, cycle, baseline, scope)
        outcomes.update(result.pop("outcomes"))
        totals.update(result)
    return dict(totals) | {"outcomes": dict(outcomes)}


def overview(lake, *, live=None, scan=False, chosen=None):
    state = lake.snapshot()
    scope = state["scope"]
    history = loop.cycles(state)
    current = loop.current(state)
    chosen_cycle = next((row for row in history if row["id"] == chosen), None) if chosen else (
        history[-1] if history else None
    )
    projects = catalog(ApplicationStorage.open())
    projects[scope] = lake.project
    dataset_rows = []
    collections = []
    for key, project in projects.items():
        row = {"scope": key, "name": project.project_root.name, "path": str(project.project_root), "partitions": []}
        dataset_rows.append(row)
        try:
            plans = partitions(project)
        except (ValueError, OSError):
            row["unavailable"] = True
            continue
        row["partitions"] = [{"id": plan["partition_id"], "counts": plan["proposal"]["counts"]} for plan in plans]
        if scan and key != scope:
            try:
                owner = ModelLake(project).snapshot()
                collecting = loop.current(owner)
                if (collecting and "preparation" not in collecting and scope in collecting["scopes"]
                        and owner["active"] == collecting["baseline_id"]):
                    baseline = owner["versions"][collecting["baseline_id"]]
                    collections.append({"cycle_id": collecting["id"], "scope": key, "name": row["name"],
                                        "path": row["path"], "baseline_id": baseline["id"],
                                        "baseline_name": baseline["name"] or "Registered baseline",
                                        "feedback": _summarize(lake.project, collecting, baseline, key,
                                                               partitions(lake.project), live)})
            except (ValueError, OSError):
                pass
        if scan and chosen_cycle == current and current and key in current["scopes"]:
            row["feedback"] = _summarize(
                project, current, state["versions"][current["baseline_id"]], scope, plans,
                live if key == scope else None,
            )
    prepared = (chosen_cycle or {}).get("preparation")
    result = {"scope": scope, "revision": state["revision"], "active": state["active"],
              "policy": state["policy"], "current": current["id"] if current else None,
              "cycles": history, "datasets": dataset_rows, "attempts": [], "candidates": [],
              "composition": None, "collections": collections}
    if not prepared:
        return result
    snapshot_id = prepared["snapshot_id"]
    runs, receipts = _run_state(lake.project, None)
    related = {row["run_id"]: row for row in runs if row["plan"]["snapshot_id"] == snapshot_id
               and not row.get("evaluation") and (parent_of(row["plan"]) or {}).get("version_id") == chosen_cycle["baseline_id"]}
    tests = {test["snapshot_id"] for test in prepared["tests"]}
    evaluated = {chosen_cycle["baseline_id"], *(item["id"] for item in state["versions"].values()
                                              if loop.candidate_of(state, chosen_cycle, item))}
    evaluation_runs = {row["run_id"]: row for row in runs if row.get("evaluation")
                       and (row["evaluation"].get("selection") or {}).get("snapshot_id") in tests
                       and row["evaluation"].get("model_version_id") in evaluated}
    submission_ids = set()
    for receipt in receipts:
        intent = receipt.get("intent", {})
        run_id = receipt.get("run_id")
        training = (intent.get("snapshot_id") == snapshot_id
                    and (intent.get("registered_parent") or {}).get("version_id") == chosen_cycle["baseline_id"])
        evaluation = (receipt["kind"] == "evaluation" and intent.get("snapshot_id") in tests
                      and intent.get("model_version_id") in evaluated)
        if training or evaluation or run_id in related or run_id in evaluation_runs:
            submission_ids.add(run_id)
            run = related.get(run_id) or evaluation_runs.get(run_id) or {}
            result["attempts"].append({"submission_id": receipt["submission_id"], "kind": receipt["kind"],
                                       "run_id": run_id, "state": run.get("state") or receipt["phase"],
                                       "name": intent.get("experiment_name"), "progress": run.get("progress"),
                                       "error": (run.get("error") or {}).get("code") or receipt.get("error")})
    for run_id, run in (related | evaluation_runs).items():
        if run_id not in submission_ids:
            result["attempts"].append({"run_id": run_id, "kind": "evaluation" if run.get("evaluation") else "training",
                                       "state": run["state"], "progress": run.get("progress"),
                                       "error": (run.get("error") or {}).get("code")})
    frozen = adaptation._snapshot(lake.project, snapshot_id)
    composition = adaptation.composition_snapshot.read_receipt(frozen)
    result["composition"] = {key: composition[key] for key in ("contributions", "replay")}
    source = state["versions"][chosen_cycle["baseline_id"]]["source"]
    policy_metrics = {rule["metric"] for rule in chosen_cycle["policy"]["rules"]}
    result["metric_labels"] = {
        metric["id"]: metric["label"]
        for metric in metric_catalog(source["plan"]["task_identity"]["task_kind"], source["classes"], {})["metrics"]
        if metric["id"] in policy_metrics
    }
    for item in state["versions"].values():
        if not loop.candidate_of(state, chosen_cycle, item):
            continue
        decision = chosen_cycle.get("decision") or {}
        pins = decision.get("evidence") if decision.get("candidate_id") == item["id"] else None
        result["candidates"].append({"id": item["id"], "status": item["status"],
                                     "comparisons": loop.comparisons(state, chosen_cycle, item, pins)})
    return result


def prepare(lake, *, revision, cycle_id, sources, replay_count, replay_seed, dataset_guard):
    app = ApplicationStorage.open()
    with lake._change(revision) as (directory, state):
        cycle = loop.current(state)
        loop.require(cycle and cycle["id"] == cycle_id and "preparation" not in cycle
                     and state["active"] == cycle["baseline_id"])
        baseline = lake._version(state, cycle["baseline_id"])
        lake._verify_version(directory, baseline)
    loop.require(len(sources) == len(cycle["scopes"])
                 and sorted(item["scope"] for item in sources) == cycle["scopes"])
    selected = []
    feedback_ids = {}
    for source in sources:
        scope = source["scope"]
        project = app.open_project(scope)
        partition = adaptation._partition(project, source["partition_id"])
        snapshot = adaptation._snapshot(project, partition["population_snapshot_id"])
        labels = [row.label for row in snapshot.spec.class_map]
        assignments = partition["proposal"]["assignments"]
        members = []
        for row in partition["members"]:
            key, path = row["id"], row["path"]
            if assignments[key] == "validation":
                members.append(key)
            elif assignments[key] == "train":
                with dataset_guard(project.project_root), dataset_lifecycle_lock(project.project_root):
                    rows = loop.eligible_rows(loop.feedback_rows(project, path, labels, cycle, baseline, state["scope"]))
                if rows:
                    feedback_ids[scope, key] = {obs["request_id"] for obs in rows}
                    members.append(key)
        if not members:
            raise CompositionError("Select a reviewed partition with validation data or eligible cycle feedback.")
        selected.append(source | {"member_ids": members, "require_feedback": True})
    if len(feedback_ids) < cycle["target"]:
        raise CompositionError("The selected training partitions do not meet the eligible image target.")
    intent = {"sources": sorted(sources, key=lambda row: row["scope"]),
              "replay_count": replay_count, "replay_seed": replay_seed}
    if cycle.get("intent") != intent:
        with lake._change(revision) as (directory, state):
            loop.commit(lake, directory, state, loop.PLAN, cycle_id=cycle_id, intent=intent)
            revision = state["revision"]
    prepared = adaptation.compose(
        app, lake.project, version_id=baseline["id"], role=baseline["source"]["role"],
        sources=selected, replay_count=replay_count, replay_seed=replay_seed,
        state_reader=read_state, dataset_guard=dataset_guard,
    )
    composition = prepared["composition"]
    count = 0
    for member in composition["members"].values():
        qualifying = False
        for origin in member["origins"]:
            if origin["contribution"] != "new" or member["role"] != "train":
                continue
            expected = feedback_ids.get((origin["scope"], origin["member_id"]))
            actual = {row["observation_id"] for row in origin["feedback"]}
            if not expected or expected != actual:
                raise CompositionError("Cycle feedback changed during preparation. Refresh and prepare again.")
            qualifying = True
        count += qualifying
    if count < cycle["target"]:
        raise CompositionError("The unique eligible training population is below the target after deduplication.")
    if len(composition["independent_tests"]) > 8:
        raise CompositionError("This cycle exceeds Model Lake's retained evaluation capacity.")
    with lake._change(revision) as (directory, state):
        # The immutable receipt can be safely reused if publication completed
        # before the cycle event was recorded.
        retained = adaptation._snapshot(lake.project, prepared["snapshot_id"])
        loop.require(adaptation.composition_snapshot.read_receipt(retained) == composition)
        for test in composition["independent_tests"]:
            adaptation._snapshot(lake.project, test["snapshot_id"])
        loop.commit(lake, directory, state, loop.PREPARE, cycle_id=cycle_id,
                    snapshot_id=prepared["snapshot_id"], tests=composition["independent_tests"],
                    eligible_images=count)
    return prepared["snapshot_id"]


def decide(lake, *, revision, cycle_id, decision, candidate_id, evidence, reason, acknowledged):
    lake._reason(reason)
    if decision == "adopt":
        loop.require(acknowledged and candidate_id is not None, "human_loop_acknowledgment_required")
        with lake._change(revision) as (_, state):
            cycle = loop.current(state)
            loop.require(cycle and cycle["id"] == cycle_id and "preparation" in cycle)
            baseline = lake._version(state, cycle["baseline_id"])
            candidate = lake._version(state, candidate_id)
            loop.require(candidate["status"] == "candidate" and loop.candidate_of(state, cycle, candidate))
            loop.require(type(evidence) is list, "human_loop_evidence_required")
            loop.comparisons(state, cycle, candidate, evidence)
        # Ancestry checks acquire the registry lock themselves.
        for test in cycle["preparation"]["tests"]:
            frozen = adaptation._snapshot(lake.project, test["snapshot_id"])
            for item in (baseline, candidate):
                adaptation.assert_independent_test(
                    lake.project, adaptation.training_plan_from_dict(item["source"]["plan"]), frozen,
                )
    with lake._change(revision) as (directory, state):
        if decision == "rollback":
            history = loop.cycles(state)
            loop.require(history and history[-1]["id"] == cycle_id and candidate_id is None and evidence is None)
            lake._verify_version(directory, lake._version(state, history[-1]["baseline_id"]))
            loop.commit(lake, directory, state, loop.ROLLBACK, cycle_id=cycle_id,
                        previous_active=state["active"], reason=reason)
            return
        if decision == "adopt":
            for item in (baseline, candidate):
                lake._verify_version(directory, item)
                lake._require_legacy_selection(state, item)
        if decision in {"reject", "retain"}:
            loop.require(candidate_id is not None)
            lake._version(state, candidate_id)
        if decision == "reject" and candidate_id is not None:
            from core.trainer.annotation_use import hold
            with hold(lake.project, candidate_id, exclusive=True):
                loop.commit(lake, directory, state, loop.DECIDE, cycle_id=cycle_id, decision=decision,
                            candidate_id=candidate_id, evidence=evidence, previous_active=state["active"], reason=reason)
            return
        loop.commit(lake, directory, state, loop.DECIDE, cycle_id=cycle_id, decision=decision,
                    candidate_id=candidate_id, evidence=evidence, previous_active=state["active"], reason=reason)

"""Learning-cycle events share Model Lake's revision and checkpoint custody."""

from collections import Counter
from uuid import uuid4

from . import annotation_feedback, training_run as domain
from .model_lake import _fail
from .model_lake_science import compare, evaluate_rules
from .training_initialization import describe_parent, parent_of

START = "human_loop_start"
PLAN = "human_loop_plan"
PREPARE = "human_loop_prepare"
DECIDE = "human_loop_decide"
ROLLBACK = "human_loop_rollback"
FIELDS = {
    START: ("cycle_id", "baseline_id", "previous_active", "scopes", "target", "policy"),
    PLAN: ("cycle_id", "intent"),
    PREPARE: ("cycle_id", "snapshot_id", "tests", "eligible_images"),
    DECIDE: ("cycle_id", "decision", "candidate_id", "evidence", "previous_active", "reason"),
    ROLLBACK: ("cycle_id", "previous_active", "reason"),
}


def cycles(state):
    history = {}
    for event in state["events"]:
        action = event["action"]
        if action == START:
            history[event["cycle_id"]] = {"id": event["cycle_id"], "started_at": event["at"],
                                           **{key: event[key] for key in FIELDS[START][1:]}}
        elif action in FIELDS:
            cycle = history[event["cycle_id"]]
            if action == PLAN:
                cycle["intent"] = event["intent"]
            elif action == PREPARE:
                cycle["preparation"] = {key: event[key] for key in FIELDS[PREPARE][1:]}
            elif action == DECIDE:
                cycle["decision"] = {key: event[key] for key in ("decision", "candidate_id", "evidence", "reason")}
            else:
                cycle["rollback"] = {"at": event["at"], "reason": event["reason"]}
    return list(history.values())


def current(state):
    items = cycles(state)
    return items[-1] if items and "decision" not in items[-1] else None


def require(condition, code="human_loop_conflict"):
    if not condition:
        _fail(code)


def _activate(state, item):
    previous = state["active"]
    if previous is not None and previous != item["id"]:
        state["versions"][previous]["status"] = "superseded"
    state["active"] = item["id"]
    item["status"] = "active"


def candidate_of(state, cycle, item):
    version = state["versions"].get(cycle["baseline_id"])
    plan = item["source"]["plan"]
    return (version is not None and "preparation" in cycle
            and plan["snapshot_id"] == cycle["preparation"]["snapshot_id"]
            and parent_of(plan) == describe_parent(state["scope"], version))


def _evaluations(item, snapshot_id):
    return {key: entry for key, entry in item["evaluations"].items()
            if entry["result"]["evaluation"]["dataset"] == "independent_test"
            and (entry["result"]["evaluation"].get("selection") or {}).get("snapshot_id") == snapshot_id}


def comparisons(state, cycle, item, pins=None):
    baseline = state["versions"][cycle["baseline_id"]]
    records = []
    if pins is not None:
        require(type(pins) is list and len(pins) == len(cycle["preparation"]["tests"]))
    for index, test in enumerate(cycle["preparation"]["tests"]):
        snapshot = test["snapshot_id"]
        left, right = _evaluations(baseline, snapshot), _evaluations(item, snapshot)
        pairs = []
        for before_id, before in left.items():
            for after_id, after in right.items():
                match = compare(before["contract"], after["contract"],
                                baseline["source"]["train_images"], item["source"]["train_images"])
                rules = evaluate_rules(before["observations"], after["observations"], cycle["policy"]["rules"])
                eligible = (match["classification"] == "strict"
                            and item["source"]["sha256"] != baseline["source"]["sha256"]
                            and all(row["outcome"] == "passed" for row in rules if row["rule"]["required"]))
                pairs.append({"baseline_evaluation_id": before_id, "candidate_evaluation_id": after_id,
                              "comparison": match, "rules": rules, "eligible": eligible})
        if pins is not None:
            pin = pins[index]
            require(type(pin) is dict and set(pin) == {"snapshot_id", "baseline_evaluation_id", "candidate_evaluation_id"}
                    and pin["snapshot_id"] == snapshot)
            pairs = [pair for pair in pairs if all(pair[key] == pin[key] for key in
                     ("baseline_evaluation_id", "candidate_evaluation_id"))]
            require(len(pairs) == 1 and pairs[0]["eligible"], "human_loop_evidence_required")
        best = min(pairs, key=lambda pair: (
            pair["comparison"]["classification"] != "strict",
            pair["baseline_evaluation_id"], pair["candidate_evaluation_id"],
        ), default=None)
        first = left.get(best["baseline_evaluation_id"]) if best else next(iter(left.values()), None)
        records.append({**test, "baseline_count": len(left), "candidate_count": len(right),
                        "images": len(first["contract"]["images"]) if first else None,
                        "settings": first["result"]["evaluation"]["settings"] if first else None,
                        "pair": best})
    return records


def apply(state, event):
    """Check transitions against the historical registry before projecting them."""
    from .operational_campaign import campaigns, closure

    action = event["action"]
    key = event["cycle_id"]
    domain._uuid(key)
    history = cycles(state)
    latest = history[-1] if history else None
    if action == START:
        require(current(state) is None and not any(row["id"] == key for row in history))
        require(not campaigns(state) or closure(state) is not None)
        item = state["versions"][event["baseline_id"]]
        require(item["status"] not in {"rejected", "unregistered"}
                and event["previous_active"] == state["active"])
        require(item["status"] != "candidate" or not any(candidate_of(state, cycle, item) for cycle in history),
                "human_loop_candidate_requires_adoption")
        scopes = event["scopes"]
        require(type(scopes) is list and 1 <= len(scopes) <= 12 and scopes == sorted(set(scopes)))
        for scope in scopes:
            domain._sha(scope)
        require(type(event["target"]) is int and 1 <= event["target"] <= 2998)
        require(state["policy"] is not None and event["policy"] == state["policy"], "human_loop_policy_required")
        _activate(state, item)
        return
    require(latest is not None and latest["id"] == key)
    baseline = latest["baseline_id"]
    if action == ROLLBACK:
        decision = latest.get("decision") or {}
        require(decision.get("decision") == "adopt" and "rollback" not in latest
                and state["active"] == event["previous_active"] == decision["candidate_id"]
                and state["versions"][baseline]["status"] == "superseded")
        _activate(state, state["versions"][baseline])
        return
    require("decision" not in latest)
    if action == PLAN:
        require(state["active"] == baseline and "preparation" not in latest)
        intent = event["intent"]
        require(type(intent) is dict and set(intent) == {"sources", "replay_count", "replay_seed"}
                and intent != latest.get("intent"))
        sources = intent["sources"]
        require(type(sources) is list and len(sources) == len(latest["scopes"]))
        require(all(type(row) is dict and set(row) == {"scope", "partition_id"} for row in sources))
        require([row["scope"] for row in sources] == latest["scopes"])
        for row in sources:
            domain._sha(row["partition_id"])
        count, seed = intent["replay_count"], intent["replay_seed"]
        require(count is None or (type(count) is int and 0 <= count <= 2998))
        require(type(seed) is int and 0 <= seed < 2**32)
        return
    if action == PREPARE:
        require(state["active"] == baseline and "preparation" not in latest and "intent" in latest)
        domain._sha(event["snapshot_id"])
        require(not any((row.get("preparation") or {}).get("snapshot_id") == event["snapshot_id"] for row in history))
        require(type(event["eligible_images"]) is int and latest["target"] <= event["eligible_images"] <= 2998)
        tests = event["tests"]
        require(type(tests) is list and 1 <= len(tests) <= 12)
        require(len({test["snapshot_id"] for test in tests}) == len(tests))
        scoped = set()
        for test in tests:
            require(set(test) == {"scope", "partition_id", "snapshot_id"})
            for identity in test.values():
                domain._sha(identity)
            scoped.add(test["scope"])
        require(set(latest["scopes"]) <= scoped and all(
            any(test["scope"] == row["scope"] and test["partition_id"] == row["partition_id"] for test in tests)
            for row in latest["intent"]["sources"]
        ))
        return
    decision = event["decision"]
    require(decision in {"adopt", "reject", "retain", "end"}
            and event["previous_active"] == state["active"])
    if decision == "end":
        require(event["candidate_id"] is None and event["evidence"] is None)
        return
    require(state["active"] == baseline)
    item = state["versions"][event["candidate_id"]]
    require(candidate_of(state, latest, item) and item["status"] == "candidate")
    if decision == "adopt":
        require(type(event["evidence"]) is list)
        comparisons(state, latest, item, event["evidence"])
        _activate(state, item)
    else:
        require(event["evidence"] is None)
        if decision == "reject":
            require((state["baseline"] or {}).get("version_id") != item["id"])
            item["status"] = "rejected"


def start(lake, *, revision, baseline_id, scopes, target):
    with lake._change(revision) as (directory, state):
        item = lake._version(state, baseline_id)
        lake._verify_version(directory, item)
        lake._require_legacy_selection(state, item)
        key = uuid4().hex
        commit(lake, directory, state, START, cycle_id=key, baseline_id=baseline_id, scopes=scopes,
               target=target, policy=state["policy"], previous_active=state["active"])
        return key


def commit(lake, directory, state, action, **fields):
    apply(state, {"action": action, **fields})
    lake._commit(directory, state, action, **fields)


def feedback_rows(project, path, labels, cycle, baseline, model_scope):
    if annotation_feedback._file_info(project.project_root,
                                      annotation_feedback.journal_path(project.project_root, path)) is None:
        return []
    state = annotation_feedback.read_state(project.project_root, path, labels, project.scope_id)
    require(state["status"] != "unavailable", "human_loop_feedback_unavailable")
    journal = annotation_feedback.read_journal(project.project_root, path, project.scope_id)
    require(all(row["request_id"] in journal.observations for row in state["observations"]),
            "human_loop_feedback_unavailable")
    observations = []
    for row in state["observations"]:
        batch = state["batches"].get(row["batch_id"])
        if not batch or batch["inference"].get("human_loop_cycle") != cycle["id"]:
            continue
        runner = batch["inference"]["runner"]
        if (runner.get("version_id") == baseline["id"] and runner.get("project_scope") == model_scope
                and runner.get("checkpoint_sha256") == baseline["source"]["sha256"]
                and runner.get("destination_scope") == project.scope_id and not runner.get("preview")):
            observations.append(row | {"latest_save": row["save_id"] == journal.save_id})
    return observations


def eligible_rows(rows):
    current = [row for row in rows if row["latest_save"]]
    if any(not row["eligible"] for row in current):
        return []
    return current


def feedback_counts(project, members, labels, cycle, baseline, model_scope):
    outcomes = Counter()
    eligible = unresolved = excluded = unavailable = 0
    for path in members:
        try:
            rows = feedback_rows(project, path, labels, cycle, baseline, model_scope)
        except (ValueError, OSError, KeyError):
            unavailable += 1
            continue
        for row in rows:
            outcome = (row["decision"] or {}).get("outcome", "reviewed_empty")
            outcomes[outcome] += 1
        if eligible_rows(rows):
            eligible += 1
        elif any(row["latest_save"] and row["evidence_status"] == "unresolved" for row in rows):
            unresolved += 1
        elif rows:
            excluded += 1
    return {"eligible": eligible, "unresolved": unresolved, "excluded": excluded,
            "unavailable": unavailable, "outcomes": dict(outcomes)}

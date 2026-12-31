"""Prospective authority for the first closed operational adaptation cycle.

The declaration is issued by the backend from a frozen partition and a ready
preparation, before execution. Operator attestations are explicitly distinct
from independently verified facts. No original-domain retention is inferred.
"""
from datetime import datetime

from . import training_run as domain, training_submission_store as submissions
from .model_lake import _digest, _fail, ModelLakeError
from .model_lake_science import evaluate_rules, validate_rules
from .evaluation import validate_settings, OPERATIONAL_INFERENCE_PROFILE

ROLE = "target_operational"
DECLARATION = "declare_operational_campaign"
ADOPTION = "adopt_operational"
ROLLBACK = "rollback_operational"
CLOSURE = "close_operational_campaign"
ACTIVATIONS = {"promote", "select", "rollback", ADOPTION, ROLLBACK}
CRITERIA = ("min_images", "min_groups", "min_instances_per_class", "min_ap_ppm")


def _require(condition, code="campaign_evidence_invalid"):
    if not condition:
        _fail(code)


def validate_criteria(value):
    _require(type(value) is dict and set(value) == set(CRITERIA), "campaign_criteria_invalid")
    for key in CRITERIA:
        limit = 1_000_000 if key in ("min_ap_ppm", "min_instances_per_class") else 95
        _require(type(value[key]) is int and 1 <= value[key] <= limit, "campaign_criteria_invalid")


def _time(value):
    return datetime.fromisoformat(value)


def _record(state, key):
    domain._sha(key)
    for event in state["events"]:
        if event["action"] == DECLARATION and event["campaign"]["id"] == key:
            return event
    _fail("campaign_not_found")


def campaigns(state):
    return [event["campaign"] for event in state["events"] if event["action"] == DECLARATION]


def closure(state):
    """The operator's final decision to give up the project's only reservation."""
    return next((event for event in state["events"] if event["action"] == CLOSURE), None)


def status(state):
    if closure(state) is not None:
        return "closed"
    return "adopted" if any(event["action"] == ADOPTION for event in state["events"]) else "active"


def inference_parameters(settings):
    """The operator-chosen prospective evaluation parameters bind annotation.

    Batch/seed belong to the evaluation record; single-image annotation is
    explicitly CPU FP32. Downstream UI geometry filters are not AP metrics.
    """
    validate_settings(settings)
    _require(settings.get("inference_profile")==OPERATIONAL_INFERENCE_PROFILE,
             "campaign_inference_profile_required")
    _require(set(settings)=={"image_size","batch_size","confidence_ppm","iou_ppm",
                              "max_detections","seed","precision","inference_profile"})
    return {"imgsz":settings["image_size"],"conf":settings["confidence_ppm"]/1e6,
            "iou":settings["iou_ppm"]/1e6,"max_det":settings["max_detections"],
            "half":False,"augment":False,"agnostic_nms":False,"rect":False}


def selection(state):
    for event in reversed(state["events"]):
        if event["action"] in (ADOPTION,ROLLBACK):
            adopted=event["action"]==ADOPTION
            key=event["report"]["campaign_id"] if adopted else event["campaign_id"]
            settings=_record(state,key)["campaign"]["settings"]
            return {"kind":"registered" if adopted else "intake",
                    "id":event["version_id"] if adopted else event["intake_id"],
                    "campaign_id":key,"retention":"unknown","device":"cpu",
                    "evaluation_settings":settings,"inference_parameters":inference_parameters(settings)}
        if event["action"] in ACTIVATIONS:
            return None
    return None


def _snapshot_rows(snapshot):
    files = {f.relative_path: f.sha256 for f in snapshot.manifest.files}
    return {m.stable_image_id: [files[m.image_path], m.annotation_semantic_digest]
            for m in snapshot.manifest.members}


def partition_binding(project, partition_id):
    """Reopen all three immutable seals and reconcile retained group roles."""
    from . import partition_store as partitions
    from .paths import resolve_training_root
    from .materialized_snapshot import load_materialized_snapshot
    domain._sha(partition_id)
    try:
        plan = next((p for p in partitions.list_plans(project) if p["partition_id"] == partition_id), None)
        _require(plan is not None, "campaign_partition_required")
        root = resolve_training_root(project=project)
        snapshots = {role:load_materialized_snapshot(root,plan[role+"_snapshot_id"])
                     for role in ("population","training","test")}
        labels = [row.label for row in snapshots["population"].spec.class_map]
        classes = snapshots["population"].spec.class_map_digest
        _require(all(s.spec.class_map_digest == classes for s in snapshots.values()))
        assignments = plan["proposal"]["assignments"]
        groups = {}
        for group in plan["proposal"]["groups"]:
            domain._sha(group["id"])
            for member in group["members"]:
                _require(member not in groups and group["role"] == assignments[member])
                groups[member] = group["id"]
        raw = _snapshot_rows(snapshots["population"])
        _require(set(raw) == set(assignments) == set(groups))
        _require(raw == {m["id"]:[m["image_sha256"],m["annotation_sha256"]] for m in plan["members"]})
        for role, expected in (("training",{"train","validation"}),("test",{"test"})):
            _require(_snapshot_rows(snapshots[role]) == {k:v for k,v in raw.items() if assignments[k] in expected})
        rows = [[key,*raw[key],assignments[key],groups[key]] for key in sorted(raw)]
        return {key:plan[key] for key in ("partition_id","population_snapshot_id",
                "training_snapshot_id","test_snapshot_id")} | {"rows":rows,"classes":labels,
                "class_map_digest":classes,"review_digest":_digest([plan["settings"],plan["review"],plan["screen"]])}
    except ModelLakeError:
        raise
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as error:
        raise ModelLakeError("campaign_partition_unverified") from error


def _members(partition, role):
    return {row[0] for row in partition["rows"] if row[3] == role}


def _validate_partition(value):
    from .class_map_identity import class_map_digest
    domain._fields(value,("partition_id","population_snapshot_id","training_snapshot_id",
                          "test_snapshot_id","rows","classes","class_map_digest","review_digest"))
    for name in ("partition_id","population_snapshot_id","training_snapshot_id","test_snapshot_id",
                 "class_map_digest","review_digest"):
        domain._sha(value[name])
    labels=value["classes"]
    _require(type(labels) is list and 1 <= len(labels) <= 1000 and class_map_digest(labels)==value["class_map_digest"])
    rows=value["rows"]
    _require(type(rows) is list and 3<=len(rows)<=10000)
    seen, groups, hashes=set(),{},{}
    for row in rows:
        _require(type(row) is list and len(row)==5)
        key, raw, annotation, role, group=row
        for field in (key,raw,annotation,group):
            domain._sha(field)
        _require(key not in seen and role in ("train","validation","test","excluded"))
        seen.add(key)
        _require(groups.setdefault(group,role)==role and hashes.setdefault(raw,role)==role)
    _require(rows==sorted(rows,key=lambda row:row[0]))
    _require(all(_members(value,role) for role in ("train","validation","test")))
    _require(len(_members(value,"test"))<=95)


def validate_campaign(record, scope, row, policy, revision):
    from .training_submission_intent import validate_recorded_intent
    from .model_intake import TENSOR_ORIGINS
    domain._fields(record,("schema_version","id","scope","revision","role","store_id","anchor","partition",
        "preparation","criteria","settings","policy","reviewed","independence_attested","reason"))
    _require(record["schema_version"]==1 and record["scope"]==scope and record["revision"]==revision
             and record["role"]==ROLE)
    domain._uuid(record["store_id"])
    _require(row["origin"]["kind"] in TENSOR_ORIGINS and
             record["anchor"]=={"id":row["id"],"sha256":row["sha256"]})
    _require(record["reviewed"] is True and record["independence_attested"] is True)
    _require(type(record["reason"]) is str and 0<len(record["reason"].strip())<=500)
    _require(policy is not None and record["policy"]==policy)
    validate_rules(policy["rules"])
    partition=record["partition"]
    _validate_partition(partition)
    prepared=record["preparation"]
    domain._fields(prepared,("intent","intent_sha256","publication_id"))
    domain._sha(prepared["publication_id"])
    intent=prepared["intent"]
    validate_recorded_intent("training",intent)
    _require(prepared["intent_sha256"]==submissions._digest({"kind":"training","intent":intent})
             and intent["project_scope"]==scope and intent.get("prepare_only") is True
             and intent.get("tensor_parent")=={"version_id":row["id"],"sha256":row["sha256"],"trust_acknowledged":True})
    _require(intent["snapshot_id"]==partition["training_snapshot_id"])
    _require(set(intent["split"]["train_member_ids"])==_members(partition,"train")
             and set(intent["split"]["validation_member_ids"])==_members(partition,"validation"))
    validate_criteria(record["criteria"])
    inference_parameters(record["settings"])
    from models.ultralytics.train.rank_evidence import require_capacity
    require_capacity(len(_members(partition,"test")),record["settings"]["max_detections"],
                     classes=len(partition["classes"]),segmentation=intent["model"].endswith("-seg.pt"))
    target=[item for item in partition["rows"] if item[3]=="test"]
    _require(len(target)>=record["criteria"]["min_images"] and
             len({item[4] for item in target})>=record["criteria"]["min_groups"],"campaign_coverage_insufficient")
    _require(record["id"]==_digest(["operational-campaign-v1",{k:v for k,v in record.items() if k!="id"}]))


def preconditions(state, runs, receipts):
    """Read-only guidance; never substitutes for the admission/replay checks."""
    records=campaigns(state)
    reasons=[]
    ready=[r for r in receipts if r.get("kind")=="training" and r.get("phase")=="preparing"
           and r.get("intent",{}).get("tensor_parent") is not None
           and (r.get("preparation") or {}).get("phase")=="ready"]
    phase="blocked"
    if not records:
        if state["policy"] is None: reasons.append("Save a prospective comparison policy.")
        if state["active"] is not None: reasons.append("An active model is already selected.")
        if runs or state["versions"] or any(e["action"]=="attach_intake_evaluation" for e in state["events"]):
            reasons.append("This first-cycle authority requires a fresh project history without earlier runs or retained evaluation evidence.")
        if len(receipts)>1: reasons.append("More than one submission already exists; the first cycle cannot be reconstructed.")
        if len(ready)!=1 or len(receipts)!=1: reasons.append("Exactly one ready tensor preparation is required.")
        if not reasons: phase="ready_to_reserve"
    else:
        record=records[0]
        prep=record["preparation"]["intent"]["submission_id"]
        chosen=selection(state)
        if closure(state) is not None:
            phase="closed"
        elif chosen:
            phase="adopted" if chosen["kind"]=="registered" else "restored"
        elif (len(receipts)>3 or len(runs)>3
              or any(r.get("phase") in ("failed","cancelled","abandoned","interrupted") for r in receipts)
              or any(r.get("state") in domain.TERMINAL-{"SUCCEEDED"} for r in runs)):
            reasons.append("Extra, failed or interrupted submissions prevent this first-cycle qualification. Retry and campaign recovery are not supported. Close the campaign to resume ordinary evaluations.")
        else:
            others=[r for r in receipts if r["submission_id"]!=prep]
            originals=[r for r in others if r.get("intent",{}).get("preparation")==record["preparation"]["intent"]]
            training=[r for r in receipts if r["submission_id"]==prep]
            by_id={r["run_id"]:r for r in runs}
            def succeeded(r):
                return by_id.get(r.get("run_id"),{}).get("state")=="SUCCEEDED"
            if len(training)!=1 or len(originals)>1 or (not originals and (others or runs)):
                reasons.append("Execution does not follow the reserved original-evaluation, adaptation, candidate-evaluation order.")
            elif not originals: phase="evaluate_original"
            elif not succeeded(originals[0]): phase="await_original"
            elif not training[0].get("run_id"): phase="adapt"
            elif not succeeded(training[0]): phase="await_adaptation"
            elif len(others)==1: phase="evaluate_candidate"
            elif len(others)==2: phase="assess" if all(succeeded(r) for r in others) else "await_candidate"
            else: reasons.append("Campaign history is not the expected closed sequence.")
    return {"revision":state["revision"],"phase":phase,"can_declare":phase=="ready_to_reserve",
            "ready_preparation_id":ready[0]["submission_id"] if len(ready)==1 else None,
            "run_count":len(runs),"receipt_count":len(receipts),"reasons":reasons}


def declare(lake,directory,state,store,row,partition_id,preparation_id,criteria,settings,
            reviewed,independence_attested,reason):
    from .storage_resources import _run_state
    from .training_run_paths import _decode_marker
    from .provider_dataset_publication import read_publication, PublicationError
    _require(reviewed is True and independence_attested is True,"campaign_declaration_required")
    lake._reason(reason)
    validate_criteria(criteria)
    validate_settings(settings)
    domain._uuid(preparation_id)
    _require(not campaigns(state),"campaign_already_declared")
    _require(state["active"] is None,"selection_ineligible")
    _require(state["policy"] is not None,"policy_required")
    # Do not infer a complete campaign from an arbitrary or retrospective genesis.
    runs,receipts=_run_state(lake.project,store)
    _require(not runs and len(receipts)==1 and not state["versions"]
             and not any(e["action"]=="attach_intake_evaluation" for e in state["events"]),
             "campaign_history_unverified")
    receipt=receipts[0]
    prepared=receipt.get("preparation") or {}
    _require(receipt["submission_id"]==preparation_id and receipt["kind"]=="training"
             and receipt["phase"]=="preparing" and prepared.get("phase")=="ready","campaign_preparation_required")
    partition=partition_binding(lake.project,partition_id)
    try:
        publication=read_publication(lake.project.provider_dataset_destination(),prepared["publication_id"],include_assets=False)
    except PublicationError as error:
        raise ModelLakeError("campaign_preparation_required") from error
    _require(publication is not None,"campaign_preparation_required")
    record={"schema_version":1,"scope":state["scope"],"revision":state["revision"]+1,"role":ROLE,
            "store_id":_decode_marker(store._marker)["store_id"],"anchor":{"id":row["id"],"sha256":row["sha256"]},
            "partition":partition,"preparation":{"intent":receipt["intent"],"intent_sha256":receipt["intent_sha256"],
            "publication_id":prepared["publication_id"]},"criteria":criteria,"settings":settings,"policy":state["policy"],
            "reviewed":reviewed,"independence_attested":independence_attested,"reason":reason}
    record["id"]=_digest(["operational-campaign-v1",record])
    validate_campaign(record,state["scope"],row,state["policy"],state["revision"]+1)
    state["schema_version"]=4
    lake._commit(directory,state,DECLARATION,campaign=record)
    return record


def close(lake,directory,state,store,campaign_id,reason):
    """Record that the reservation is given up; evidence and receipts stay intact.

    Failed work, an unsuccessful assessment and a rejected candidate do not by
    themselves express this decision, so none of them releases the reservation.
    """
    from .storage_resources import _run_state, StorageResourceError
    _record(state,campaign_id)
    _require(closure(state) is None,"campaign_closed")
    _require(status(state)=="active","campaign_closure_ineligible")
    try:
        runs,receipts=_run_state(lake.project,store)
    except StorageResourceError as error:
        raise ModelLakeError("campaign_history_unverified") from error
    _require(not any(run["state"] not in domain.TERMINAL for run in runs)
             and not any(receipt["phase"]=="accepted" or receipt["phase"]=="preparing"
                         and (receipt.get("preparation") or {}).get("phase")!="ready" for receipt in receipts),
             "campaign_operation_pending")
    lake._commit(directory,state,CLOSURE,campaign_id=campaign_id,reason=reason)


def _pair_facts(record, first, child, second):
    from .evaluation import comparison
    from .training_initialization import tensor_of

    source = child["source"]
    plan = source["plan"]
    parent = tensor_of(plan)
    partition = record["partition"]
    prep = record["preparation"]
    _require(parent is not None and parent["operation"] == "adapt"
             and parent["version_id"] == record["anchor"]["id"]
             and parent["checkpoint_sha256"] == record["anchor"]["sha256"]
             and parent["class_map_digest"] == partition["class_map_digest"]
             and child["parent"] is None, "campaign_parent_mismatch")
    _require(plan["snapshot_id"] == partition["training_snapshot_id"]
             and source["publication_id"] == prep["publication_id"]
             and source["store_id"] == record["store_id"]
             and source["classes"] == partition["classes"]
             and set(plan["split_plan"]["train_member_ids"]) == _members(partition,"train")
             and set(plan["split_plan"]["validation_member_ids"]) == _members(partition,"validation"),
             "campaign_preparation_mismatch")
    left, right = first["result"], second["result"]
    targets = _members(partition,"test")
    for entry in (first, second):
        result = entry["result"]
        intent = result["evaluation"]
        _require(intent["dataset"] == "independent_test"
                 and intent.get("ranking_version") == 1
                 and intent["selection"]["snapshot_id"] == partition["test_snapshot_id"]
                 and set(intent["selection"]["member_ids"]) == targets
                 and set(entry["contract"]["images"]) == targets
                 and result["project_scope"] == record["scope"]
                 and intent["settings"] == record["settings"],
                 "campaign_population_mismatch")
        _require(entry["proof"]["run"]["store_id"] == record["store_id"],
                 "campaign_history_unverified")
    _require(left["evaluation"].get("intake_id") == record["anchor"]["id"]
             and right["evaluation"].get("source_run_id") == source["run_id"]
             and right["evaluation"].get("source_output_sha256") == source["output_sha256"]
             and right["evaluation"].get("checkpoint_role") == source["role"]
             and right["evaluation"].get("model_version_id") == child["id"],
             "campaign_parent_mismatch")
    technical = comparison(left, right)
    comparable = {key: technical[key] for key in ("classification", "differences")}
    outcomes = evaluate_rules(first["observations"], second["observations"], record["policy"]["rules"])
    test = [row for row in partition["rows"] if row[3] == "test"]
    criteria = record["criteria"]
    groups = len({row[4] for row in test})
    classes = right["metrics"]["classes"]
    instances = [row["instances"] for row in classes]
    coverage = (len(test) >= criteria["min_images"] and groups >= criteria["min_groups"]
                and len(classes) == len(partition["classes"])
                and all(row["class_id"] == index and row["label"] == partition["classes"][index]
                        and row["instances"] >= criteria["min_instances_per_class"]
                        for index, row in enumerate(classes)))
    observations = second["observations"]
    groups_to_check = ("box","mask") if right["evaluation"]["pixel_mode"]=="per_class" else ("box",)
    metric_names=[f"{group}.map50_95" for group in groups_to_check]
    metric_names.extend(f"class.{index}.{group}.map50_95"
                        for group in groups_to_check for index in range(len(classes)))
    scores=[observations.get(name) for name in metric_names]
    adequate = coverage and all(score is not None and score * 1_000_000 >= criteria["min_ap_ppm"]
                                for score in scores)
    return comparable, outcomes, {"images":len(test), "groups":groups,
            "instances_per_class":instances,"meets_declared_coverage":coverage,
            "minimums":criteria,"ap50_95":dict(zip(metric_names,scores))}, adequate


def _check_history(record, event_at, first, child, second, history):
    """Validate retained chronology against the three actual submission/run bindings."""
    from .training_submission_intent import validate_recorded_intent
    _require(type(history) is list and len(history) == 3, "campaign_history_unverified")
    expected = [first["result"]["run_id"],child["source"]["run_id"],second["result"]["run_id"]]
    _require(len(set(expected)) == 3, "campaign_history_unverified")
    intents = []
    previous = None
    for index, entry in enumerate(history):
        domain._fields(entry, ("run","receipt"))
        run, receipt = entry["run"], entry["receipt"]
        _require(run["run_id"] == expected[index] and run["state"] == "SUCCEEDED"
                 and run["scope_id"] == record["scope"] and run["store_id"] == record["store_id"]
                 and receipt["scope_id"] == record["scope"] and receipt["store_id"] == record["store_id"]
                 and receipt["run_id"] == run["run_id"] and receipt["phase"] == "associated"
                 and receipt["kind"] == ("training" if index == 1 else "evaluation")
                 and run["submission"] == submissions.binding(receipt)
                 and receipt["intent_sha256"] == submissions._digest({"kind":receipt["kind"],"intent":receipt["intent"]}),
                 "campaign_history_unverified")
        _require(_time(run["created_at"]) >= _time(event_at)
                 and _time(run["finished_at"]) >= _time(run["created_at"])
                 and (previous is None or _time(run["created_at"]) >= previous),
                 "campaign_chronology_unverified")
        previous = _time(run["finished_at"])
        validate_recorded_intent(receipt["kind"],receipt["intent"])
        intents.append(receipt["intent"])
        if index != 1:
            proof = (first if index == 0 else second)["proof"]
            _require(_time(receipt["created_at"]) >= _time(event_at)
                     and run["evaluation"] == proof["execution"]["evaluation"]
                     and run["plan"] == proof["execution"]["plan"]
                     and run["result"]["output_sha256"] == proof["run"]["output_sha256"]
                     and run["result"]["request_sha256"] == proof["run"]["request_sha256"]
                     and run["created_at"] == proof["run"]["created_at"]
                     and run["finished_at"] == proof["run"]["finished_at"],"campaign_history_unverified")
        else:
            source = child["source"]
            _require(run["plan"] == source["plan"] and run["result"]["output_sha256"] == source["output_sha256"]
                     and run["result"]["request_sha256"] == source["request_sha256"]
                     and receipt["publication_id"] == record["preparation"]["publication_id"]
                     and receipt["intent_sha256"] == record["preparation"]["intent_sha256"],
                     "campaign_preparation_mismatch")
    left, training, right = intents
    _require(training == record["preparation"]["intent"] and left["preparation"] == training
             and right["source_run_id"] == child["source"]["run_id"]
             and right["model_version_id"] == child["id"]
             and right["checkpoint_role"] == child["source"]["role"],
             "campaign_history_unverified")
    for intent in (left,right):
        _require(intent["dataset"] == "independent_test" and intent["snapshot_id"] == record["partition"]["test_snapshot_id"]
                 and intent["settings"] == record["settings"],"campaign_history_unverified")


def _history(lake, store, event, first, child, second):
    from .storage_resources import _run_state
    from .training_run_paths import _decode_marker
    record = event["campaign"]
    _require(_decode_marker(store._marker)["store_id"] == record["store_id"], "campaign_history_unverified")
    runs, receipts = _run_state(lake.project,store)
    expected = [first["result"]["run_id"],child["source"]["run_id"],second["result"]["run_id"]]
    _require(len(runs) == len(receipts) == 3 and {run["run_id"] for run in runs} == set(expected)
             and {receipt["run_id"] for receipt in receipts} == set(expected),"campaign_history_unverified")
    by_run = {run["run_id"]:run for run in runs}
    by_receipt = {receipt["run_id"]:receipt for receipt in receipts}
    return [{"run":by_run[key],"receipt":by_receipt[key]} for key in expected]


def _report(record, event_at, revision, first, child, second, history, row):
    from .model_exposure import upstream_conflicts
    _check_history(record,event_at,first,child,second,history)
    comparable, outcomes, coverage, adequate = _pair_facts(record, first, child, second)
    target=[entry for entry in record["partition"]["rows"] if entry[3]=="test"]
    target_ids={entry[0] for entry in target}
    target_hashes={entry[1] for entry in target}
    for entry in (first,second):
        target_hashes.update(entry["contract"]["images"].values())
    upstream, conflicts=upstream_conflicts(row,target_ids,target_hashes)
    required = [row for row in outcomes if row["rule"]["required"]]
    report = {
        "schema_version": 1, "revision": revision, "campaign_id": record["id"],
        "baseline": {"id": record["anchor"]["id"], "evaluation_id": first["result"]["output_sha256"]},
        "candidate": {"id": child["id"], "evaluation_id": second["result"]["output_sha256"]},
        "policy_id": record["policy"]["id"], "history_sha256": _digest(history),
        "comparability": comparable, "outcomes": outcomes, "coverage": coverage,
        "adequacy": "meets_declared_policy" if adequate else "below_declared_policy",
        "eligible": comparable["classification"] == "strict" and adequate and not conflicts
                    and bool(required) and all(rule["outcome"] == "passed" for rule in required),
        "independence": "conflict" if conflicts else "operator_attested_target",
        "local_exclusions":"conflict" if conflicts else "verified_closed_cycle",
        "retention": "unknown", "upstream_membership":upstream, "conflicts":conflicts,
        "statistical_adequacy":"missing","evaluation_settings":record["settings"],
        "inference_parameters":inference_parameters(record["settings"]),"device":"cpu",
        "near_duplicates_checked":False,
        "scientific_promotion": False, "adopted": False, "activated": False,
    }
    report["id"] = _digest(["operational-assessment-v1", report])
    return report


def _unchanged_policy(state,event):
    _require(state["policy"] == event["campaign"]["policy"] and not any(
        item["action"] == "set_policy" for item in state["events"][event["revision"]:]),
        "campaign_policy_changed")


def live_assessment(lake, directory, state, store, campaign_id, intake_evidence_id, version_id, evidence_id):
    from .model_lake_registry import intake_evaluations
    from .model_exposure import imported_assessment
    event = _record(state,campaign_id)
    record = event["campaign"]
    _require(closure(state) is None,"campaign_closed")
    _unchanged_policy(state,event)
    _require(not any(item["action"] == ADOPTION for item in state["events"]),
             "campaign_already_adopted")
    row = lake._verified_intake(directory,state,record["anchor"]["id"])
    child = lake._version(state,version_id)
    lake._verify_version(directory,child)
    _require(child["status"] == "candidate" and state["active"] is None,"selection_ineligible")
    first = intake_evaluations(state,row["id"]).get(intake_evidence_id)
    _require(first is not None,"evaluation_required")
    second = lake._evidence(child,evidence_id)
    _require(partition_binding(lake.project,record["partition"]["partition_id"]) == record["partition"],
             "campaign_partition_unverified")
    direct = imported_assessment(lake.project,state,row,first,child,second)
    _require(not (set(direct["conflicts"])-{"upstream_training_overlap","upstream_validation_overlap"})
             and direct["local_exclusions"] == "verified_direct_parent", "campaign_exposure_unverified")
    history = _history(lake,store,event,first,child,second)
    return _report(record,event["at"],state["revision"],first,child,second,history,row), history


def replay_adoption(replay, staged, event):
    from .model_lake_registry import intake_evaluations
    report = event["report"]
    declaration = _record(replay,report["campaign_id"])
    record = declaration["campaign"]
    _unchanged_policy(replay,declaration)
    _require(status(replay) == "active")
    row = staged[record["anchor"]["id"]]
    _require(row["sha256"] == record["anchor"]["sha256"])
    child = replay["versions"][event["version_id"]]
    first = intake_evaluations(replay,row["id"])[report["baseline"]["evaluation_id"]]
    second = child["evaluations"][report["candidate"]["evaluation_id"]]
    expected = _report(record,declaration["at"],event["revision"]-1,first,child,second,event["history"],row)
    _require(expected == report and report["eligible"] and child["status"] == "candidate"
             and replay["active"] is None and event["previous_active"] is None
             and event["limitations_acknowledged"] is True)
    child["status"] = "active"
    replay["active"] = child["id"]


def anchor_entry(lake, directory, state):
    """Project a verified rollback anchor as a loadable, typed original."""
    from .model_lake_registry import intake_evaluations
    current = selection(state)
    _require(current is not None and current["kind"] == "intake" and state["active"] is None,
             "rollback_ineligible")
    record = _record(state, current["campaign_id"])["campaign"]
    row = lake._verified_intake(directory, state, current["id"])
    adoption = next(event for event in state["events"] if event["action"] == ADOPTION
                    and event["report"]["campaign_id"] == record["id"])
    original = intake_evaluations(state,row["id"])[adoption["report"]["baseline"]["evaluation_id"]]
    execution = original["proof"]["execution"]
    return {"id":row["id"],"name":row["name"],"status":"active","intake":True,
            "source":{"plan":execution["plan"],"software":execution["software"],
                      "classes":record["partition"]["classes"],"sha256":row["sha256"],
                      "bytes":row["bytes"],"role":"original"}}


def replay_closure(replay, event):
    _record(replay,event["campaign_id"])
    _require(status(replay) == "active")


def replay_rollback(replay, staged, event):
    previous = selection(replay)
    _require(previous is not None and previous["kind"] == "registered"
             and previous["id"] == replay["active"] == event["previous_active"] == event["version_id"]
             and previous["campaign_id"] == event["campaign_id"])
    record = _record(replay,event["campaign_id"])["campaign"]
    _require(event["intake_id"] == record["anchor"]["id"]
             and staged[event["intake_id"]]["sha256"] == record["anchor"]["sha256"])
    replay["versions"][event["version_id"]]["status"] = "superseded"
    replay["active"] = None

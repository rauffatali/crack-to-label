"""Comparison of independently verified evidence across registered model versions."""

from decimal import Decimal
import math
from .model_lake import _fail
from .model_lake_metrics import CLASS_FIELDS, FOREGROUND_FIELDS, rule_metric


def validate_rules(rules):
    if type(rules) is not list or not 1 <= len(rules) <= 32:
        _fail("invalid_policy")
    identities = set()
    for rule in rules:
        if type(rule) is not dict or set(rule) != {"metric", "direction", "minimum", "required"}:
            _fail("invalid_policy")
        metric, minimum = rule["metric"], rule["minimum"]
        if (not rule_metric(metric) or metric in identities
                or rule["direction"] not in ("maximize", "minimize")
                or type(minimum) not in (int, float) or not -1 <= minimum <= 1
                or type(rule["required"]) is not bool):
            _fail("invalid_policy")
        identities.add(metric)
    if not any(rule["required"] for rule in rules):
        _fail("required_rule_missing")


def evaluate_rules(baseline, candidate, rules):
    validate_rules(rules)
    outcomes = []
    for rule in rules:
        metric = rule["metric"]
        before, after = baseline.get(metric), candidate.get(metric)
        improvement = None
        if before is None or after is None:
            outcome = "missing_required" if rule["required"] else "unavailable"
        else:
            delta = Decimal(str(after)) - Decimal(str(before))
            if rule["direction"] == "minimize":
                delta = -delta
            outcome = "passed" if delta >= Decimal(str(rule["minimum"])) else "failed"
            improvement = float(delta)
        outcomes.append({"rule": rule, "baseline": before, "candidate": after,
                         "improvement": improvement, "outcome": outcome})
    return outcomes


def compare(baseline, candidate, baseline_train, candidate_train):
    dimensions = ("dataset_role", "population", "images", "settings", "algorithm", "metric_schema",
                  "geometry", "pixels", "task", "framework")
    differences = [key for key in dimensions if baseline[key] != candidate[key]]
    if baseline.get("annotations") != candidate.get("annotations"):
        differences.append("annotation_commitment")
    images = baseline["images"] | candidate["images"]
    for training in (baseline_train, candidate_train):
        if images.keys() & training.keys() or set(images.values()) & set(training.values()):
            differences.append("training_overlap")
            break
    if differences:
        return {"classification": "incompatible", "differences": differences}
    environment = baseline["environment"]
    other = candidate["environment"]
    differences = sorted(key for key in environment.keys() | other.keys()
                         if environment.get(key) != other.get(key))
    return {"classification": "environment_differences" if differences else "strict",
            "differences": differences}


def metrics(verified, pixels):
    result = {}
    for prefix, row in [("", verified), *((f"class.{row['class_id']}.", row) for row in verified["classes"])]:
        for group in ("box", "mask"):
            for name, value in (row[group] or {}).items():
                result[prefix + group + "." + name] = value
    if pixels is None:
        return result
    classes = pixels["classes"]
    for row in classes:
        prefix = f"pixel.class.{row['class_id']}."
        result.update({prefix + key: row.get(key) for key in CLASS_FIELDS})
        result.update({prefix + "foreground_positive." + key: row["foreground_positive"].get(key)
                       for key in FOREGROUND_FIELDS})
    for key in ("mean_iou", "mean_dice", "mean_precision", "mean_recall", "global_iou", "global_dice", "global_precision", "global_recall"):
        values = [row[key] for row in classes if row.get(key) is not None]
        if values:
            reducer = "image_mean_" if key.startswith("mean") else "class_global_"
            result["pixel.macro." + reducer + key.split("_", 1)[1]] = math.fsum(values) / len(values)
    intersection = sum(row["global_intersection"] for row in classes)
    truth, predicted, union = (sum(row["global_" + key] for row in classes)
                               for key in ("truth", "predicted", "union"))
    for name, numerator, denominator in (
        ("iou", intersection, union), ("dice", 2 * intersection, truth + predicted),
        ("precision", intersection, predicted), ("recall", intersection, truth),
    ):
        result["pixel.micro." + name] = numerator / denominator if denominator else None
    return result


def _projection(proof, result):
    execution = proof["execution"]
    intent = result["evaluation"]
    files = {name: digest for name, _, digest in execution["files"]}
    members = result["population"]["member_ids"]
    provenance = result["provenance"]
    pixels = result["pixel_metrics"]
    contract = {
        "dataset_role": intent["dataset"], "population": result["population"],
        "images": {member: files[member + ".png"] for member in members},
        "annotations": {member: files[member + ".txt"] for member in members},
        "settings": intent["settings"], "algorithm": result["algorithm"],
        "metric_schema": result["metrics"]["schema_version"], "geometry": provenance["geometry_policy"],
        "pixels": None if pixels is None else {key: pixels[key] for key in
                                              ("schema_version", "mode", "geometry", "prediction")},
        "task": provenance["task_identity"], "framework": provenance["framework_version"],
        "environment": {key: provenance[key] for key in ("platform", "device", "execution_profile", "software")},
    }
    return {"proof": proof, "result": result, "contract": contract, "observations": metrics(result["metrics"], pixels)}


def verify_evidence(item, source, version_id, scope, evidence_id):
    from .model_lake_evidence import replay
    from .model_lake import canonical_json

    if type(item) is not dict or "proof" not in item:
        _fail("evaluation_evidence_invalid")
    result = replay(item["proof"], source, version_id, scope, evidence_id)
    if canonical_json(_projection(item["proof"], result)) != canonical_json(item):
        _fail("evaluation_evidence_invalid")


def evidence(project, run_id, source, version_id):
    from .training_run_store import TrainingRunStore
    from .training_verified_output import open_verified_output
    from .model_lake_evidence import capture, replay

    store = TrainingRunStore.open(project=project)
    run = store.get(run_id).to_dict()
    if "evaluation" not in run:
        _fail("evaluation_checkpoint_mismatch")
    with open_verified_output(store, run) as output:
        proof = capture(run, output)
        result = replay(proof, source, version_id, project.scope_id, run["result"]["output_sha256"])
    return _projection(proof, result)

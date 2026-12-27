"""S3 design contract; not a live S1 eligibility or adoption path.

Evaluate authenticated backend facts without wire admission or lifecycle writes.
"""

from dataclasses import asdict, dataclass

from . import training_run as domain
from .model_exposure import Member, Reservation, _members, inspect_history
from .model_lake import MAX_ARTIFACT_BYTES, MAX_REGISTRY_BYTES, MAX_VERSIONS, _digest, canonical_json
from .model_lake_metrics import rule_metric
from .model_lake_science import evaluate_rules


def _require(condition):
    if not condition:
        raise ValueError("invalid_assessment_evidence")


@dataclass(frozen=True, slots=True)
class Origin:
    kind: str
    scope: str
    version: str
    digest: str
    size: int
    membership: str
    exposure: tuple[Member, ...]
    parent: str | None

    def __post_init__(self):
        for value in (self.scope, self.version, self.digest):
            domain._sha(value)
        domain._integer(self.size, 1, MAX_ARTIFACT_BYTES)
        _require(self.kind in ("imported", "catalog", "transfer", "registered"))
        if self.parent is not None:
            domain._sha(self.parent)
            _require(self.kind in ("registered", "transfer"))
        _require(type(self.exposure) is tuple)
        if self.kind == "transfer":
            _require(self.parent is not None and self.membership == "inherited" and not self.exposure)
        elif self.membership == "unknown":
            _require(not self.exposure)
        else:
            _require(self.membership in ("partial", "verified"))
            _members(self.exposure)

    @property
    def key(self):
        return _digest(["weight-origin-v1", asdict(self)])


def _lineage(chain):
    _require(type(chain) is tuple and 1 <= len(chain) <= MAX_VERSIONS)
    seen = set()
    previous = None
    remaining = MAX_REGISTRY_BYTES
    for node in reversed(chain):
        _require(type(node) is Origin and (node.scope, node.version) not in seen)
        remaining -= len(canonical_json(asdict(node)))
        _require(remaining >= 0)
        seen.add((node.scope, node.version))
        _require(node.parent == (previous.key if previous else None))
        if node.kind == "transfer":
            _require(node.scope != previous.scope and (node.digest, node.size) == (previous.digest, previous.size))
        elif previous:
            _require(node.scope == previous.scope)
        previous = node
    return previous.key


@dataclass(frozen=True, slots=True)
class Evaluation:
    receipt: str
    population: str
    model: str
    reservation: str
    annotation: str
    transform: str
    settings: str
    scores: tuple[tuple[str, float], ...]

    def __post_init__(self):
        for value in (self.receipt, self.population, self.model, self.reservation, self.annotation,
                      self.transform, self.settings):
            domain._sha(value)
        _require(type(self.scores) is tuple and 1 <= len(self.scores) <= 32)
        for row in self.scores:
            _require(type(row) is tuple and len(row) == 2 and rule_metric(row[0])
                     and type(row[1]) in (int, float) and 0 <= row[1] <= 1)
        _require(len(dict(self.scores)) == len(self.scores))

    @property
    def comparison_key(self):
        return self.population, self.reservation, self.annotation, self.transform, self.settings


@dataclass(frozen=True, slots=True)
class Assessment:
    baseline: tuple[Origin, ...]
    candidate: tuple[Origin, ...]
    left: Evaluation
    right: Evaluation
    reservation: Reservation
    programme: str
    head: str
    policy: str
    acquisition: str
    review: str
    declaration: str
    rules: tuple[tuple[str, str, float, bool], ...]
    reuse_permission: str | None

    def __post_init__(self):
        for value in (self.programme, self.head, self.policy, self.acquisition, self.review, self.declaration):
            domain._sha(value)
        if self.reuse_permission is not None:
            domain._sha(self.reuse_permission)
        _require(type(self.reservation) is Reservation and type(self.left) is Evaluation and type(self.right) is Evaluation)
        _require(_lineage(self.baseline) == self.left.model and _lineage(self.candidate) == self.right.model)
        _require(self.baseline[0].scope == self.candidate[0].scope)
        _require(type(self.rules) is tuple and 1 <= len(self.rules) <= 32)
        for rule in self.rules:
            _require(type(rule) is tuple and len(rule) == 4 and rule_metric(rule[0]) and rule[1] == "maximize"
                     and type(rule[2]) in (int, float) and -1 <= rule[2] <= 1 and type(rule[3]) is bool)
        _require(any(rule[3] for rule in self.rules) and len({rule[0] for rule in self.rules}) == len(self.rules))

    @property
    def commitment(self):
        return _digest(["target-assessment-v1", asdict(self.left), asdict(self.right), self.reservation.key,
                        self.programme, self.head, self.policy, self.rules, self.acquisition, self.review,
                        self.declaration, self.reuse_permission])


def assess_target(pair, events, trusted_commitment):
    """The trusted commitment must be independently resolved after verifying receipts and policy chronology."""
    _require(type(pair) is Assessment)
    history = inspect_history(pair.programme, events, pair.head, pair.reservation)
    conflicts = set(history.conflicts)
    reservation = pair.reservation
    if reservation.role != "target_operational" or pair.left.reservation != reservation.key:
        conflicts.add("reservation_role")
    if history.reused and pair.reuse_permission is None:
        conflicts.add("reuse_not_approved")
    # Matching evaluation settings are not evidence of shared model ancestry.
    if pair.baseline[-1].key != pair.candidate[-1].key:
        conflicts.add("anchor_mismatch")
    # A reservation must be present in the authenticated campaign history,
    # before any operational evaluation or selection of that population.
    reserves = [event for event in events if event.purpose == "operational_reserve"
                and event.reservation == reservation.key and set(event.members) == set(reservation.members)]
    if not reserves:
        conflicts.add("reservation_missing")
    elif len(reserves) != 1:
        conflicts.add("reservation_duplicate")
    elif any(event.sequence < reserves[0].sequence and event.reservation == reservation.key
             and event.purpose in ("operational", "selection") for event in events):
        conflicts.add("reservation_not_prior")
    if pair.left.receipt == pair.right.receipt or pair.baseline[0].digest == pair.candidate[0].digest:
        conflicts.add("identical_checkpoint")
    coverage = set()
    identities = {}
    for node in pair.baseline + pair.candidate:
        if node.membership != "inherited":
            coverage.add(node.membership)
        if node.kind == "registered" and node.membership != "verified":
            conflicts.add("local_membership_unverified")
        if node.exposure and reservation.excludes(node.exposure):
            conflicts.add("weight_exposure")
        if identities.setdefault((node.scope, node.version), node.key) != node.key:
            conflicts.add("contradictory_origin")
    technical = pair.left.comparison_key == pair.right.comparison_key
    rules = [dict(metric=name, direction=direction, minimum=delta, required=required)
             for name, direction, delta, required in pair.rules]
    outcomes = evaluate_rules(dict(pair.left.scores), dict(pair.right.scores), rules) if technical else []
    passed = bool(outcomes) and all(row["outcome"] == "passed" for row in outcomes if row["rule"]["required"])
    verified = type(trusted_commitment) is str and trusted_commitment == pair.commitment
    parent = next(node for node in pair.candidate if node.kind != "transfer").parent
    return {"technical": technical, "upstream": sorted(coverage), "conflicts": sorted(conflicts),
            "reused": history.reused, "outcomes": outcomes, "retention": "unknown",
            "parent": parent, "anchor": pair.candidate[-1].key,
            "limited": verified and not conflicts and passed, "adopted": False, "activated": False,
            "near_duplicates_checked": False}

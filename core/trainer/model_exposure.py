"""Production retained-exposure checks and prospective design contracts.

Member, Reservation, Exposure and inspect_history above the production
assessment helpers are S3 design contracts, not live S1 authority.
"""

from dataclasses import asdict, dataclass

from . import training_run as domain
from .model_lake import MAX_EVENTS, MAX_REGISTRY_BYTES, _digest, canonical_json
from .model_lake_science import compare
from .training_continuation import continuation_of


@dataclass(frozen=True)
class Member:
    scope: str
    image: str
    group: str
    raw: str
    derived: str | None = None

    def __post_init__(self):
        for value in (self.scope, self.image, self.group, self.raw):
            domain._sha(value)
        if self.derived is not None:
            domain._sha(self.derived)


def _members(rows):
    if (type(rows) is not tuple or not 1 <= len(rows) <= 9998
            or any(type(row) is not Member for row in rows)
            or len({(row.scope, row.image) for row in rows}) != len(rows)):
        raise ValueError("invalid_exposure_members")


def _aliases(rows):
    return ({(row.scope, row.image) for row in rows}, {row.group for row in rows},
            {digest for row in rows for digest in (row.raw, row.derived) if digest is not None})


@dataclass(frozen=True)
class Reservation:
    identity: str
    revision: int
    role: str
    members: tuple[Member, ...]

    def __post_init__(self):
        domain._sha(self.identity)
        domain._integer(self.revision, 1, 2**63 - 1)
        if self.role not in ("target_operational", "original_operational", "final_study"):
            raise ValueError("invalid_reservation")
        _members(self.members)

    @property
    def key(self):
        return _digest(["model-reservation-v1", asdict(self)])

    def excludes(self, rows):
        _members(rows)
        return any(a & b for a, b in zip(_aliases(self.members), _aliases(rows), strict=True))


def genesis(programme):
    domain._sha(programme)
    return _digest(["model-programme-v1", programme])


@dataclass(frozen=True)
class Exposure:
    programme: str
    sequence: int
    previous: str
    model: str
    purpose: str
    members: tuple[Member, ...]
    reservation: str | None

    @property
    def seal(self):
        return _digest(["model-exposure-v1", asdict(self)])


@dataclass(frozen=True)
class History:
    conflicts: tuple[str, ...]
    reused: bool


def inspect_history(programme, events, trusted_head, reservation):
    """The expected head must come from the backend, independently of the submitted history."""
    domain._sha(trusted_head)
    if type(events) is not tuple or not 1 <= len(events) <= MAX_EVENTS or type(reservation) is not Reservation:
        raise ValueError("missing_exposure_history")
    previous = genesis(programme)
    conflicts = set()
    reused = False
    remaining = MAX_REGISTRY_BYTES
    aliases = _aliases(reservation.members)
    for index, event in enumerate(events, 1):
        if (type(event) is not Exposure or event.programme != programme or event.previous != previous
                or type(event.sequence) is not int or event.sequence != index):
            raise ValueError("invalid_exposure_history")
        domain._sha(event.model)
        _members(event.members)
        remaining -= len(canonical_json(asdict(event)))
        if remaining < 0:
            raise ValueError("exposure_history_capacity")
        training = event.purpose in ("train", "tuning", "validation")
        final = event.purpose in ("final", "final_reserve")
        if training:
            if event.reservation is not None:
                raise ValueError("invalid_training_event")
        elif final or event.purpose in ("selection", "operational", "operational_reserve"):
            domain._sha(event.reservation)
        else:
            raise ValueError("invalid_exposure_purpose")
        previous = event.seal
        same = event.reservation == reservation.key
        overlap = any(a & b for a, b in zip(aliases, _aliases(event.members), strict=True))
        if same and set(event.members) != set(reservation.members):
            conflicts.add("reservation_substitution")
        if overlap:
            if training or final or not same:
                conflicts.add(event.purpose)
            if event.purpose in ("selection", "operational"):
                reused = True
    if previous != trusted_head:
        raise ValueError("unverified_exposure_head")
    if reservation.role == "final_study":
        conflicts.add("final_study")
    return History(tuple(sorted(conflicts)), reused)


def legacy_origin(state, source, resolve_run):
    """Trace both registered checkpoints and resumed phases for a new decision."""
    from .model_lake import _fail
    from .training_initialization import describe_parent, parent_of, tensor_of

    seen = set()
    plan = source["plan"]
    for _ in range(MAX_EVENTS):
        if tensor_of(plan):
            return False
        if resume := continuation_of(plan):
            key = ("run", resume["source_run_id"])
            if key in seen:
                _fail("training_source_unverified")
            seen.add(key)
            plan = resolve_run(resume)
        elif parent := parent_of(plan):
            key = ("version", parent["version_id"])
            item = state["versions"].get(parent["version_id"])
            if (key in seen or item is None or item["status"] in ("rejected", "unregistered")
                    or describe_parent(state["scope"], item) != parent):
                _fail("training_source_unverified")
            seen.add(key)
            plan = item["source"]["plan"]
        else:
            return True
    _fail("training_source_unverified")


def registered_assessment(state, comparison):
    """Project only retained facts. Legacy records lack authenticated acquisition and programme history."""
    from .training_initialization import tensor_of
    baseline = comparison["baseline"]
    versions = state["versions"]
    left, right = versions[baseline["version_id"]], versions[comparison["candidate"]]
    first = left["evaluations"][baseline["evaluation_id"]]["contract"]
    second = right["evaluations"][comparison["evaluation_id"]]["contract"]
    technical = compare(first, second, {}, {})
    members = first["images"].keys() | second["images"].keys()
    hashes = set(first["images"].values()) | set(second["images"].values())
    conflicts = set()
    missing = {"acquisition_groups", "programme_history", "reservation", "upstream_membership"}
    chains = []
    for item in (left, right):
        chain = []
        while item is not None:
            source = item["source"]
            plan = source["plan"]
            chain.append(item["id"])
            if imported := tensor_of(plan):
                chain.append(imported["version_id"])
                entry = state.get("intake", {}).get(imported["version_id"])
                if entry:
                    _,known=upstream_conflicts(entry,set(members),hashes)
                    conflicts.update(known)
                while entry and entry["origin"]["kind"] == "tensor_transfer":
                    entry = entry["origin"]["source"]
                    chain.append(entry["id"])
            training = source["train_images"]
            if members.intersection(training) or hashes.intersection(training.values()):
                conflicts.add("training_overlap")
            if members.intersection(plan["split_plan"]["validation_member_ids"]):
                conflicts.add("validation_overlap")
            if continuation_of(plan):
                missing.add("continuation_ancestry")
            item = versions[item["parent"]] if item["parent"] else None
        chains.append(chain)
    if left["source"]["sha256"] == right["source"]["sha256"]:
        conflicts.add("identical_checkpoint")
    if any(contract["dataset_role"] != "independent_test" for contract in (first, second)):
        conflicts.add("non_independent_dataset")
    return {"schema_version": 1, "revision": state["revision"], "technical": technical,
            "lineages": chains, "conflicts": sorted(conflicts), "missing": sorted(missing),
            "coverage": "partial", "independence": "conflict" if conflicts else "unknown",
            "retention": "unknown", "eligible": False, "near_duplicates_checked": False}

# The following production functions use only retained upstream memberships.
# These are partial observations, never a proof of unknown pretraining history.
_EXPOSURE_FIELDS = ("train_ids","validation_ids","train_sha256","validation_sha256")


def _empty_upstream():
    return {key:set() for key in _EXPOSURE_FIELDS}


def _merge_exposure(result, other):
    for key in _EXPOSURE_FIELDS:
        result[key].update(other[key])


def chain_exposure(chain):
    facts=_empty_upstream()
    for node in chain:
        source=node["source"]
        split=source["plan"]["split_plan"]
        facts["train_ids"].update(split["train_member_ids"])
        facts["validation_ids"].update(split["validation_member_ids"])
        facts["train_sha256"].update(source["train_images"].values())
    return facts


def recorded_upstream(row):
    facts=_empty_upstream()
    for _ in range(7):
        origin=row["origin"]
        kind=origin["kind"]
        if kind in ("converted_tensor","tensor_transfer"):
            row=origin["source"]
        elif kind=="transfer":
            _merge_exposure(facts,chain_exposure(origin["chain"]))
            if "exposure" in origin:
                _merge_exposure(facts,origin["exposure"])
            return facts
        else:
            return facts
    raise ValueError("invalid_exposure_ancestry")


def upstream_conflicts(row, target_ids, target_hashes, additional=None):
    facts=recorded_upstream(row)
    if additional is not None:
        _merge_exposure(facts,additional)
    conflicts=[]
    for role,code in (("train","upstream_training_overlap"),("validation","upstream_validation_overlap")):
        if facts[role+"_ids"] & target_ids or facts[role+"_sha256"] & target_hashes:
            conflicts.append(code)
    return ("conflict" if conflicts else "partial_recorded" if any(facts.values()) else "unknown",
            sorted(conflicts))


def capture_source_exposure(project, source, *, require_publication=False):
    """Add only raw/published hashes verified against a retained source plan.

    If an older registered source publication has been reclaimed, its retained
    training hashes and split IDs still survive. A resumed phase without a
    registered source record must verify its publication before transfer.
    Do not invent missing hashes.
    """
    import hashlib
    import json
    from core.storage import StorageError
    from .provider_dataset_publication import read_publication, PublicationError
    from .materialized_snapshot import load_materialized_snapshot, MaterializationError
    from .paths import resolve_training_root, TrainerPathError

    facts=chain_exposure([{"source":source}])
    plan=source["plan"]
    train,val=facts["train_ids"],facts["validation_ids"]
    try:
        publication=read_publication(project.provider_dataset_destination(),source["publication_id"],include_assets=False)
        if publication is None or hashlib.sha256(publication.manifest).hexdigest()!=source["manifest_sha256"]:
            raise ValueError("source_publication_unverified")
        published={entry["name"]:entry["sha256"] for entry in json.loads(publication.manifest)["files"]}
        training = {m: published[m+".png"] for m in train}
        validation = {published[m+".png"] for m in val}
        if source["train_images"] and training != source["train_images"]:
            raise ValueError("source_publication_unverified")
        for digest in (*training.values(), *validation):
            domain._sha(digest)
        facts["train_sha256"].update(training.values())
        facts["validation_sha256"].update(validation)
    except (StorageError,PublicationError,ValueError,KeyError,OSError) as error:
        if require_publication:
            from .model_lake import ModelLakeError
            raise ModelLakeError("training_source_unverified") from error
    try:
        snapshot=load_materialized_snapshot(resolve_training_root(project=project),plan["snapshot_id"])
        files={entry.relative_path:entry.sha256 for entry in snapshot.manifest.files}
        raw={member.stable_image_id:files[member.image_path] for member in snapshot.manifest.members}
        if set(raw)!=train|val:
            raise ValueError("source_snapshot_unverified")
        facts["train_sha256"].update(raw[m] for m in train)
        facts["validation_sha256"].update(raw[m] for m in val)
    except (StorageError,MaterializationError,TrainerPathError,ValueError,KeyError,OSError):
        pass
    return facts


def capture_transfer_exposure(project,state,chain):
    """Freeze verified upstream membership, including every resumed phase.

    The portable registered chain retains its existing schema. A continuation
    points to a run (not a registered version), so resolve that immutable run
    commitment locally before publishing the transfer. Never consult the source
    store during replay or invent hashes for reclaimed historical populations.
    """
    from core.storage import StorageError
    from .model_lake import ModelLakeError, _fail
    from .training_continuation import recorded_source_run
    from .training_initialization import describe_parent, parent_of, tensor_of
    from .training_run_store import TrainingRunStore

    facts = chain_exposure(chain)
    source = chain[0]["source"]
    store = None
    seen = set()
    resumed_phase = False
    for _ in range(MAX_EVENTS):
        key = (source["store_id"], source["run_id"])
        if key in seen:
            _fail("training_source_unverified")
        seen.add(key)
        # A resumed phase has no registered source.train_images record. Its
        # retained, hash-bound publication supplies the actual derived hashes;
        # refuse a new transfer if that evidence can no longer be verified.
        _merge_exposure(facts, capture_source_exposure(
            project, source, require_publication=resumed_phase))
        if any(len(values) > 40000 for values in facts.values()):
            _fail("registry_capacity")
        plan = source["plan"]
        if resume := continuation_of(plan):
            if (resume["project_scope"] != state["scope"]
                    or resume["source_store_id"] != source["store_id"]):
                _fail("training_source_unverified")
            try:
                if store is None:
                    store = TrainingRunStore.open(project=project)
                run = recorded_source_run(store, resume)
            except (StorageError, domain.TrainingRunError, OSError, KeyError, ValueError) as error:
                raise ModelLakeError("training_source_unverified") from error
            if run["run_id"] != resume["source_run_id"]:
                _fail("training_source_unverified")
            source = {"run_id": run["run_id"], "store_id": run["store_id"],
                      "plan": run["plan"], "publication_id": resume["publication_id"],
                      "manifest_sha256": resume["manifest_sha256"], "train_images": {}}
            resumed_phase = True
        elif parent := parent_of(plan):
            item = state["versions"].get(parent["version_id"])
            if (item is None or describe_parent(state["scope"], item) != parent):
                _fail("training_source_unverified")
            source = item["source"]
            resumed_phase = False
        else:
            if parent := tensor_of(plan):
                intake = state.get("intake", {}).get(parent["version_id"])
                if intake is None:
                    _fail("training_source_unverified")
                _merge_exposure(facts, recorded_upstream(intake))
            if any(len(values) > 40000 for values in facts.values()):
                _fail("registry_capacity")
            return {key: sorted(values) for key, values in facts.items()}
    _fail("training_source_unverified")


def validate_transfer_exposure(chain,value):
    domain._fields(value,_EXPOSURE_FIELDS)
    base=chain_exposure(chain)
    for key in _EXPOSURE_FIELDS:
        rows=value[key]
        if (type(rows) is not list or len(rows)>40000 or rows!=sorted(set(rows))
                or not base[key].issubset(rows)):
            raise ValueError("invalid_transfer_exposure")
        for item in rows:
            domain._sha(item)


def imported_assessment(project, state, row, first, child, second):
    """Resolve the immediate imported-parent pair from verified retained facts.

    Direct train/validation exclusion is not campaign independence. No positive
    operational authorization is possible without the separate acquisition,
    reservation, review and programme evidence authority.
    """
    import hashlib
    import json
    from core.storage import StorageError
    from .evaluation import comparison
    from .materialized_snapshot import load_materialized_snapshot, MaterializationError
    from .paths import resolve_training_root, TrainerPathError
    from .provider_dataset_publication import read_publication, PublicationError
    from .training_initialization import tensor_of, describe_tensor
    from .model_lake import _fail
    from .model_lake_science import evaluate_rules

    source = child["source"]
    plan = source["plan"]
    parent = tensor_of(plan)
    if parent is None or parent["version_id"] != row["id"]:
        _fail("training_source_unverified")
    if parent != describe_tensor(state["scope"], row, plan["model_identity"]["model_digest"],
                                 plan["split_plan"]["class_map_digest"], "adapt"):
        _fail("training_source_unverified")
    left, right = first["result"], second["result"]
    technical = comparison(left, right)
    conflicts = set()
    if technical["classification"] != "strict":
        conflicts.add("technical_comparison_" + technical["classification"])
    missing = {"acquisition_groups", "programme_history", "reservation",
               "upstream_membership", "review_completeness", "statistical_adequacy",
               "policy_chronology"}
    images = (first["contract"]["images"], second["contract"]["images"])
    target_ids = set().union(*(row.keys() for row in images))
    target_hashes = set().union(*(row.values() for row in images))
    train_ids = set(plan["split_plan"]["train_member_ids"])
    val_ids = set(plan["split_plan"]["validation_member_ids"])
    if target_ids & train_ids or target_hashes & set(source["train_images"].values()):
        conflicts.add("training_overlap")
    if target_ids & val_ids:
        conflicts.add("validation_overlap")

    raw = set()
    direct_verified = False
    try:
        # Source publication verifies every sealed file digest. Do not treat a
        # validation ID map alone as proof against renamed or duplicated images.
        publication = read_publication(project.provider_dataset_destination(), source["publication_id"],
                                       include_assets=False)
        if publication is None or hashlib.sha256(publication.manifest).hexdigest() != source["manifest_sha256"]:
            raise ValueError("source_publication_unverified")
        published = {entry["name"]: entry["sha256"] for entry in json.loads(publication.manifest)["files"]}
        if any(published.get(m+".png") != source["train_images"].get(m) for m in train_ids):
            raise ValueError("source_publication_unverified")
        val_hashes = {published[m+".png"] for m in val_ids}
        if target_hashes & val_hashes:
            conflicts.add("validation_overlap")

        lsel = left["evaluation"].get("selection")
        rsel = right["evaluation"].get("selection")
        if not lsel or lsel != rsel or target_ids != set(lsel["member_ids"]):
            raise ValueError("held_out_membership_unverified")
        root = resolve_training_root(project=project)
        def raw_members(snapshot_id):
            snapshot = load_materialized_snapshot(root, snapshot_id)
            files = {f.relative_path: f.sha256 for f in snapshot.manifest.files}
            return {m.stable_image_id: files[m.image_path] for m in snapshot.manifest.members}
        local = raw_members(plan["snapshot_id"])
        target = raw_members(lsel["snapshot_id"])
        if set(local) != train_ids | val_ids or set(target) != target_ids:
            raise ValueError("snapshot_membership_unverified")
        raw = set(target.values())
        if raw & {local[m] for m in train_ids}:
            conflicts.add("training_overlap")
        if raw & {local[m] for m in val_ids}:
            conflicts.add("validation_overlap")
        direct_verified = True
    except (MaterializationError, TrainerPathError, StorageError, PublicationError,
            ValueError, KeyError, OSError):
        missing.add("direct_exposure_evidence")
    upstream, upstream_conflict = upstream_conflicts(row,target_ids,target_hashes | raw)
    conflicts.update(upstream_conflict)
    policy = state["policy"]
    outcomes = (evaluate_rules(first["observations"], second["observations"], policy["rules"])
                if policy is not None and technical["classification"] == "strict" else [])
    if policy is None:
        missing.add("policy")
    report = {
        "schema_version": 1, "revision": state["revision"],
        "baseline": {"kind": "intake", "version_id": row["id"], "evaluation_id": left["output_sha256"]},
        "candidate": {"kind": "registered", "version_id": child["id"], "evaluation_id": right["output_sha256"]},
        "policy_id": policy["id"] if policy else None,
        "comparability": {key: technical[key] for key in ("classification", "differences")},
        "outcomes": outcomes, "conflicts": sorted(conflicts), "missing": sorted(missing),
        "local_exclusions": ("conflict" if {"training_overlap","validation_overlap"} & conflicts else
                             "verified_direct_parent" if direct_verified else "unknown"),
        "independence": "conflict" if {"training_overlap","validation_overlap",
            "upstream_training_overlap","upstream_validation_overlap"} & conflicts else "unknown",
        "upstream_membership": upstream,
        "retention": "unknown", "eligible": False, "adopted": False, "activated": False,
        "scientific_promotion": False, "near_duplicates_checked": False,
    }
    report["id"] = _digest(["model-lake-import-assessment-v1", report])
    return report

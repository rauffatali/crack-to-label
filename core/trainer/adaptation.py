"""Bind S3 composition to registered checkpoint and frozen partition evidence."""

from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from . import annotation_feedback, composition_snapshot, dataset_split_plan, partition_store
from . import materialized_snapshot as sealed
from .candidate_read_context import CandidateReadContext
from .dataset_composition import CompositionError, SourceMember, merge_members, select_replay
from .geometry_policy import TrainingGeometryPolicyError
from .held_out import is_held_out
from .image_identity import ImageIndex, ImageReference, IndependenceUnverified, TestOverlap, identities, identity
from .model_lake import ModelLake
from .paths import resolve_training_root
from .output_identity import capture_app_output
from .output_inventory import InventoryError
from .provider_dataset_publication import PublicationError
from .readiness import AppOutputLifecycle, dataset_lifecycle_lock
from .training_initialization import describe_parent, parent_of
from .training_plan import training_plan_from_dict

MAX_MEMBERS = 3000
MAX_FEEDBACK_OBSERVATIONS = 20_000
TASKS = {"object_detection": "detect", "instance_segmentation": "segment"}


def _snapshot(project, identifier):
    return sealed.load_materialized_snapshot(resolve_training_root(project=project), identifier)


def _partition(project, identifier):
    for partition in partition_store.list_plans(project):
        if partition["partition_id"] == identifier:
            return partition
    raise CompositionError("The selected source partition is unavailable.")


def _groups(partition):
    result = {}
    for group in partition["proposal"]["groups"]:
        scope = partition["project_scope"]
        keys = [f'{scope}:{group["id"]}']
        for hint in group["evidence"]:
            if hint.startswith(("manual:", "gps:")):
                keys.append(hint)
            elif hint.endswith("-family"):
                continue
            else:
                keys.append(f"{scope}:{hint}")
        for identifier in group["members"]:
            result[identifier] = tuple(keys)
    return result


def _facts(partition):
    groups = _groups(partition)
    return [
        SourceMember(partition["project_scope"], partition["population_snapshot_id"], row["id"],
                     row["image_sha256"], row["annotation_sha256"], partition["proposal"]["assignments"][row["id"]],
                     groups.get(row["id"], ()))
        for row in partition["members"]
    ]


def _pixels(snapshot, descriptor):
    """Return the digest and compact measurement of a sealed image."""
    result = identity(ImageReference(snapshot, descriptor, descriptor.relative_path))
    return result.digest, result


def _pixel_identity(snapshot, descriptor):
    return _pixels(snapshot, descriptor)[0]


def _entry(snapshot, descriptor, source):
    image = descriptor[source.image_path]
    annotation = descriptor[source.annotation_path]
    data = sealed._read_file(snapshot.path / source.annotation_path)
    sealed._verify_file_bytes(data, annotation)
    return image.sha256, sealed.decode_json(data)


def _feedback(project, path, labels, image_sha, state_reader, required, status):
    try:
        journal = annotation_feedback.read_journal(project.project_root, path, project.scope_id)
        state = (annotation_feedback.state_for_verified_output(journal, image_sha, status, labels)
                 if state_reader is None else state_reader(project.project_root, path, labels))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CompositionError("Feedback provenance could not be verified.") from exc
    if state["status"] == "unavailable":
        raise CompositionError("Feedback provenance could not be verified.")
    current = [
        row for row in state["observations"]
        if journal.save_id == row["save_id"] and image_sha == row["image_sha256"]
    ]
    if any(row["evidence_status"] in ("unresolved", "preview", "checkpoint_unverified", "unlabelled")
           for row in current):
        raise CompositionError("Resolve current feedback before composing this image.")
    eligible = [row for row in current if row["eligible"]]
    if required and not eligible:
        raise CompositionError("A selected training image has no eligible current reviewed feedback.")
    if not eligible:
        return []
    return sorted(({
        "observation_id": row["request_id"], "observation_sha256": sealed.sha256(sealed.canonical_json(row)),
        "batch_id": row["batch_id"], "proposal_id": row["proposal_id"], "save_id": row["save_id"],
        "saved_identity": row["saved_identity"],
        "outcome": row["decision"]["outcome"] if row["decision"] else "reviewed_empty",
    } for row in eligible), key=lambda row: row["observation_id"])


def _live_source(project, snapshot, member, fact, *, required, state_reader, read_context=None):
    labels = [item.label for item in snapshot.spec.class_map]
    path = member.normalized_source_path
    with dataset_lifecycle_lock(project.project_root):
        status = AppOutputLifecycle(project.project_root, labels).status(path, read_context=read_context)
        if (not status.eligible or status.current_raw_identity != member.expected_raw_identity
                or status.approval_state != member.approval_state):
            raise CompositionError("A source image or approval changed. Freeze a fresh partition.")
        return _feedback(project, path, labels, fact.image_sha256, state_reader, required, status)


def _assert_geometry(inputs, plan, labels):
    from models.ultralytics.train.dataset_preparation import serialize_labels

    mapping = {label: index for index, label in enumerate(labels)}
    for _, member, annotation, _ in inputs:
        try:
            serialize_labels(plan, annotation, mapping)
        except (PublicationError, TrainingGeometryPolicyError) as exc:
            detail = (getattr(exc, "detail", None) or getattr(exc, "preparation_geometry_detail", None)
                      or getattr(exc, "code", "unsupported geometry"))
            raise CompositionError(f"{member.normalized_source_path}: {detail}") from exc


def _load_selected(project, partition, member_ids, inputs, *, task, labels, required, state_reader,
                   snapshot, role=None):
    classes = [item.label for item in snapshot.spec.class_map]
    if not set(classes) <= set(labels):
        raise CompositionError("Source classes must match parent class names exactly.")
    members = {member.stable_image_id: member for member in snapshot.manifest.members}
    files = {item.relative_path: item for item in snapshot.manifest.files}
    facts = {fact.member_id: fact for fact in _facts(partition)}
    allowed = {key for key, fact in facts.items()
               if fact.role in (("train", "validation") if role is None else (role,))}
    wanted = set(member_ids) if member_ids is not None else allowed
    if not wanted or not wanted <= allowed or (member_ids is not None and len(member_ids) != len(wanted)):
        raise CompositionError("Select members of the requested frozen source roles.")
    if len(wanted) > MAX_MEMBERS:
        raise CompositionError("The selected source exceeds the supported membership size.")
    eligible_members = [members[identifier] for identifier in sorted(wanted)]
    if role is None and any(is_held_out(member.normalized_source_path) for member in eligible_members):
        raise CompositionError("A held-out image cannot enter a training composition.")
    references = (ImageReference(snapshot, files[member.image_path], member.normalized_source_path)
                  for member in eligible_members)
    selected = []
    read_context = CandidateReadContext(project.project_root) if role is None else None
    feedback_count = sum(len(origin["feedback"]) for _, _, _, origin in inputs.values())
    for member, measured in zip(eligible_members, identities(references), strict=True):
        fact = facts[member.stable_image_id]
        image_sha, annotation = _entry(snapshot, files, member)
        if (image_sha, member.annotation_semantic_digest) != (fact.image_sha256, fact.annotation_sha256):
            raise CompositionError("Partition membership differs from its verified publication.")
        composition_snapshot.map_annotation(annotation, labels, task)
        fact = replace(fact, pixel_sha256=measured.digest)
        selected.append(fact)
        feedback = _live_source(project, snapshot, member, fact, required=required and fact.role == "train",
                                state_reader=state_reader, read_context=read_context) if role is None else []
        if read_context is not None:
            read_context.release_member_buffers(member.normalized_source_path)
        feedback_count += len(feedback)
        if feedback_count > MAX_FEEDBACK_OBSERVATIONS:
            raise CompositionError("The selected source feedback exceeds the supported observation count.")
        origin = {
            "partition_id": partition["partition_id"], "source_path": member.normalized_source_path,
            "raw_identity": member.expected_raw_identity, "class_map_digest": snapshot.spec.class_map_digest,
            "feedback": feedback, "contribution": "new" if role is None else "test",
        }
        if role is None:
            origin["live_sources"] = [{
                "scope": project.scope_id, "path": member.normalized_source_path, "labels": classes,
                "image_sha256": image_sha, "raw_identity": member.expected_raw_identity,
                "approval_state": member.approval_state, "feedback": feedback,
            }]
        inputs[fact] = (snapshot, member, annotation, origin)
    return tuple(selected)


def _ancestor_populations(project, lake, parent, first, *, include_replay, inputs, initial_plan=None, image_references=None):
    """Read exact train and validation populations of the registered ancestors."""
    from .training_continuation import continuation_of, recorded_source_run
    from .training_run_store import TrainingRunStore

    entry = first
    plan = initial_plan if initial_plan is not None else entry["source"]["plan"]
    seen = set()
    independent_tests = set()
    reservations, replay, sources = [], [], set()
    local_partitions = partition_store.list_plans(project)
    native_groups = {}
    for partition in local_partitions:
        for fact in _facts(partition):
            native_groups.setdefault(fact.image_sha256, set()).update(fact.groups)
    while True:
        if entry is not None:
            for evidence in entry["evaluations"].values():
                intent = evidence["result"]["evaluation"]
                if intent["dataset"] == "independent_test":
                    independent_tests.add(intent["selection"]["snapshot_id"])
        if plan["plan_digest"] in seen or len(seen) >= 64:
            raise CompositionError("Registered checkpoint ancestry could not be resolved.")
        seen.add(plan["plan_digest"])
        snapshot = _snapshot(project, plan["snapshot_id"])
        split = dataset_split_plan.dataset_split_plan_from_dict(plan["split_plan"])
        dataset_split_plan.validate_dataset_split_plan(split, snapshot)
        receipt = composition_snapshot.read_receipt(snapshot)
        files = {item.relative_path: item for item in snapshot.manifest.files}
        train = set(split.train_member_ids)
        validation = set(split.validation_member_ids)
        sources.update((project.scope_id, partition["partition_id"]) for partition in local_partitions
                       if plan["snapshot_id"] == partition["training_snapshot_id"])
        if receipt:
            sources.update((item["scope"], item["partition_id"]) for item in receipt["sources"])
        covered = train | validation
        reserved = []
        for member in snapshot.manifest.members:
            identifier = member.stable_image_id
            if identifier not in covered:
                continue
            name = member.normalized_source_path
            if receipt:
                origin = receipt["members"][identifier]["origins"][0]
                name = f'{origin["scope"][:12]}/{origin["source_path"]}'
            reserved.append((member, ImageReference(snapshot, files[member.image_path], name)))
        if image_references is None:
            measurements = identities(ref for _, ref in reserved)
        else:
            image_references.extend(ref for _, ref in reserved)
            measurements = (None for _ in reserved)
        for (member, reference), measured in zip(reserved, measurements, strict=True):
            identifier = member.stable_image_id
            role = "train" if identifier in train else "validation"
            image_sha = reference.descriptor.sha256
            groups = set(native_groups.get(image_sha, ()))
            if receipt:
                for origin in receipt["members"][identifier]["origins"]:
                    groups.update(origin["groups"])
            pixel = measured.digest if measured is not None else None
            fact = SourceMember(project.scope_id, snapshot.manifest.snapshot_id, identifier, image_sha,
                                member.annotation_semantic_digest, role, tuple(sorted(groups)), pixel)
            reservations.append(fact)
            if include_replay and len(seen) == 1 and role == "train":
                if is_held_out(member.normalized_source_path):
                    raise CompositionError("The registered parent trained on a held-out path.")
                _, annotation = _entry(snapshot, files, member)
                inputs[fact] = (snapshot, member, annotation, {
                    "partition_id": None, "source_path": member.normalized_source_path,
                    "raw_identity": member.expected_raw_identity, "class_map_digest": snapshot.spec.class_map_digest,
                    "feedback": [], "contribution": "replay", "parent_version_id": parent["version_id"],
                    "historical_raw_identity": member.expected_raw_identity,
                    "ancestral_origins": [
                        {key: origin[key] for key in ("scope", "snapshot_id", "member_id", "contribution")}
                        for origin in receipt["members"][identifier]["origins"]
                    ] if receipt else [],
                })
                replay.append(fact)
        if continuation := continuation_of(plan):
            store = TrainingRunStore.open(project=project)
            plan = recorded_source_run(store, continuation)["plan"]
            entry = None
        elif ancestor := parent_of(plan):
            actual, _ = lake.registered_initialization(ancestor["version_id"], ancestor["role"])
            if actual != ancestor:
                raise CompositionError("A registered ancestor differs from its pinned checkpoint.")
            entry = lake.get(ancestor["version_id"])
            plan = entry["source"]["plan"]
        else:
            break
    return reservations, replay, sources, independent_tests


def _assert_roles(members, reservations):
    roles_by_image, roles_by_group, roles_by_identity, roles_by_pixels = {}, {}, {}, {}
    for row in members:
        if row.pixel_sha256 is not None:
            roles_by_pixels[row.pixel_sha256] = row.role
        roles_by_identity[row.scope, row.member_id] = row.role
        roles_by_image[row.image_sha256] = row.role
        roles_by_group.update(dict.fromkeys(row.groups, row.role))
    for row in reservations:
        if (roles_by_image.get(row.image_sha256, row.role) != row.role
                or roles_by_identity.get((row.scope, row.member_id), row.role) != row.role
                or roles_by_pixels.get(row.pixel_sha256, row.role) != row.role
                or any(roles_by_group.get(group, row.role) != row.role for group in row.groups)):
            raise CompositionError("An image or known group conflicts with retained train, validation or test evidence.")


def _live_bindings(application, scope, snapshot, identifier, *, depth=0):
    if depth >= 64:
        raise CompositionError("Replay source ancestry exceeded its verification limit.")
    receipt = composition_snapshot.read_receipt(snapshot)
    member = next(row for row in snapshot.manifest.members if row.stable_image_id == identifier)
    if not receipt:
        return [{"scope": scope, "path": member.normalized_source_path,
                 "labels": [item.label for item in snapshot.spec.class_map]}]
    bindings = []
    for origin in receipt["members"][identifier]["origins"]:
        if origin.get("live_sources"):
            bindings.extend({k: binding[k] for k in ("scope", "path", "labels")}
                            for binding in origin["live_sources"])
        else:
            project = application.open_project(origin["scope"])
            original = _snapshot(project, origin["snapshot_id"])
            bindings.extend(_live_bindings(application, origin["scope"], original, origin["member_id"], depth=depth+1))
    return bindings


def _capture_live(application, binding, image_sha, state_reader=None, *, project=None, read_context=None):
    scope, path, labels = (binding[key] for key in ("scope", "path", "labels"))
    project = project if project is not None else application.open_project(scope)
    with dataset_lifecycle_lock(project.project_root):
        life = AppOutputLifecycle(project.project_root, labels)
        captured = capture_app_output(project.project_root, path, labels, read_context=read_context)
        status = life._status_from_identity(path, captured.identity, read_context=read_context)
        if not status.eligible:
            raise CompositionError(f"{path}: approval is unavailable, stale or revoked.")
        if captured.image_sha256 != image_sha or captured.identity.raw_identity_digest != status.approved_identity:
            raise CompositionError(f"{path}: image or approval changed.")
        feedback = _feedback(project, path, labels, image_sha, state_reader, False, status)
        pin = {**binding, "image_sha256": image_sha, "raw_identity": status.approved_identity,
               "approval_state": status.approval_state, "feedback": feedback}
        return pin, captured


class CompositionEligibilityError(CompositionError):
    def __init__(self, scope, path, contribution, *, changed=False):
        message = ("The frozen revision or reviewed feedback changed." if changed else
                   "Eligibility changed. The source, approval or reviewed feedback is unavailable, disputed or revoked.")
        super().__init__(f"{path}: {message} Freeze a new eligible composition.")
        self.scope = scope
        self.path = path
        self.contribution = contribution


def _source_pins(application, receipt):
    legacy = {}
    for row in receipt["members"].values():
        for origin in row["origins"]:
            contribution = origin["contribution"]
            if contribution not in {"new", "replay"}:
                continue
            pins = origin.get("live_sources")
            if not pins:
                scope, path = origin["scope"], origin["source_path"]
                if contribution != "new":
                    raise CompositionEligibilityError(scope, path, contribution)
                # Earlier new-source receipts already seal the revision and source publication.
                # Recover their class map and approval from that seal, never from current labels.
                try:
                    key = scope, origin["snapshot_id"]
                    if key not in legacy:
                        snapshot = _snapshot(application.open_project(scope), key[1])
                        legacy[key] = snapshot, {m.stable_image_id: m for m in snapshot.manifest.members}
                    snapshot, members = legacy[key]
                    member = members[origin["member_id"]]
                    if (member.normalized_source_path != path
                            or member.expected_raw_identity != origin["raw_identity"]
                            or snapshot.spec.class_map_digest != origin["class_map_digest"]):
                        raise ValueError("Frozen source binding differs.")
                    pins = [{"scope": scope, "path": path, "labels": [m.label for m in snapshot.spec.class_map],
                             "image_sha256": origin["image_sha256"], "raw_identity": origin["raw_identity"],
                             "approval_state": member.approval_state, "feedback": origin["feedback"]}]
                except (ValueError, OSError, KeyError) as exc:
                    raise CompositionEligibilityError(scope, path, contribution) from exc
            for pin in pins:
                yield contribution, pin


def _check_source_pins(application, pins, state_reader=None):
    from core.storage import StorageError

    scopes = {}
    for contribution, pin in pins:
        binding = {key: pin[key] for key in ("scope", "path", "labels")}
        arguments = pin["scope"], pin["path"], contribution
        try:
            if pin["scope"] not in scopes:
                project = application.open_project(pin["scope"])
                scopes[pin["scope"]] = project, CandidateReadContext(project.project_root), arguments
            project, read_context, _ = scopes[pin["scope"]]
            current, _ = _capture_live(application, binding, pin["image_sha256"], state_reader,
                                       project=project, read_context=read_context)
            read_context.release_member_buffers(pin["path"])
        except (ValueError, OSError, StorageError, KeyError) as exc:
            raise CompositionEligibilityError(*arguments) from exc
        if current != pin:
            raise CompositionEligibilityError(*arguments, changed=True)
    for _, read_context, arguments in scopes.values():
        try:
            read_context.verify_cached_inputs()
        except (InventoryError, ValueError, OSError) as exc:
            raise CompositionEligibilityError(*arguments, changed=True) from exc


@contextmanager
def composition_eligibility(project, receipt, *, dataset_guard=nullcontext):
    """Revalidate frozen source and replay pins together at the admission boundary."""
    from core.storage import ApplicationStorage, StorageError

    application = ApplicationStorage.open(root_override=project.root.parents[2])
    pins = tuple(_source_pins(application, receipt))
    roots = {}
    for contribution, pin in pins:
        scope = pin["scope"]
        if scope not in roots:
            try:
                roots[scope] = application.open_project(scope).project_root
            except (ValueError, OSError, StorageError) as exc:
                raise CompositionEligibilityError(scope, pin["path"], contribution) from exc
    with ExitStack() as stack:
        for scope in sorted(roots):
            stack.enter_context(dataset_guard(roots[scope]))
        for scope in sorted(roots):
            stack.enter_context(dataset_lifecycle_lock(roots[scope]))
        _check_source_pins(application, pins)
        yield


def assert_composition_current(project, receipt):
    with composition_eligibility(project, receipt):
        pass


def _admit_replay(application, pool, inputs, *, allow_corrected, state_reader):
    eligible, excluded = [], []
    from core.storage import StorageError

    for fact in pool:
        snapshot, original, annotation, origin = inputs[fact]
        try:
            bindings = _live_bindings(application, fact.scope, snapshot, fact.member_id)
            captures = [_capture_live(application, binding, fact.image_sha256, state_reader)
                        for binding in bindings]
            pin, image = captures[0]
            if any(other.identity.annotation_digest != image.identity.annotation_digest
                   or other_pin["approval_state"] != pin["approval_state"] for other_pin, other in captures):
                raise CompositionError("Equivalent replay origins have conflicting approved revisions.")
            if image.identity.annotation_digest != fact.annotation_sha256 and not allow_corrected:
                raise CompositionError("Annotation was superseded. Enable approved corrections to include the current revision.")
            original = replace(original, approval_state=pin["approval_state"],
                               annotation_count=image.identity.annotation_count)
            annotation = {**annotation, "approval_state": pin["approval_state"], "semantics": image.semantics}
            revised = replace(fact, annotation_sha256=image.identity.annotation_digest)
            inputs[revised] = (snapshot, original, annotation, {
                **origin, "source_path": pin["path"], "raw_identity": pin["raw_identity"],
                "feedback": pin["feedback"], "live_sources": [item for item, _ in captures],
            })
            eligible.append(revised)
        except (ValueError, OSError, StorageError, KeyError, StopIteration, IndexError) as exc:
            excluded.append({"member_id": fact.member_id, "reason": str(exc)})
    return eligible, excluded


def compose(application, project, *, version_id, role, sources, replay_count, replay_seed,
            state_reader, dataset_guard, use_corrected_replay=False):
    lake = ModelLake(project)
    parent, _ = lake.registered_initialization(version_id, role)
    entry = lake.get(version_id)
    if entry["status"] == "rejected":
        raise CompositionError("A rejected checkpoint cannot initialize adaptation.")
    labels = entry["source"]["classes"]
    task = TASKS.get(entry["source"]["plan"]["task_identity"]["task_kind"])
    if task is None:
        raise CompositionError("The registered parent task does not support composition.")
    keys = [(source["scope"], source["partition_id"]) for source in sources]
    if len(set(keys)) != len(keys) or not sources:
        raise CompositionError("Select each source revision once.")

    inputs = {}
    reservations, replay_pool, inherited_sources, independent_tests = _ancestor_populations(
        project, lake, parent, entry, include_replay=replay_count != 0, inputs=inputs,
    )
    scopes = {scope: application.open_project(scope) for scope, _ in set(keys) | inherited_sources}
    scopes[project.scope_id] = project
    partitions = {(scope, identifier): _partition(scopes[scope], identifier)
                  for scope, identifier in set(keys) | inherited_sources}
    populations = {}
    for key, partition in partitions.items():
        population_key = key[0], partition["population_snapshot_id"]
        if population_key not in populations:
            populations[population_key] = _snapshot(scopes[key[0]], population_key[1])
    reserved_tests = {(project.scope_id, identifier) for identifier in independent_tests}
    for scope in scopes.values():
        for partition in partition_store.list_plans(scope):
            reservations.extend(_facts(partition))
            if test_id := partition.get("test_snapshot_id"):
                reserved_tests.add((scope.scope_id, test_id))

    for identifier in sorted(independent_tests):
        prior = _snapshot(project, identifier)
        files = {row.relative_path: row for row in prior.manifest.files}
        receipt = composition_snapshot.read_receipt(prior)
        for member in prior.manifest.members:
            origins = receipt["members"][member.stable_image_id]["origins"] if receipt else ()
            groups = tuple(sorted({group for origin in origins for group in origin["groups"]}))
            reservations.append(SourceMember(project.scope_id, identifier, member.stable_image_id,
                                             files[member.image_path].sha256, member.annotation_semantic_digest,
                                             "test", groups, _pixel_identity(prior, files[member.image_path])))

    new = []
    for source in sorted(sources, key=lambda item: (item["scope"], item["partition_id"])):
        key = source["scope"], source["partition_id"]
        new.extend(_load_selected(scopes[key[0]], partitions[key], source["member_ids"], inputs,
                                  task=task, labels=labels, required=source["require_feedback"],
                                  state_reader=state_reader,
                                  snapshot=populations[key[0], partitions[key]["population_snapshot_id"]]))
        if len(new) + (replay_count or 0) > MAX_MEMBERS:
            raise CompositionError("Composition exceeds the supported membership size.")
    replay_pool, excluded = _admit_replay(application, replay_pool, inputs,
                                           allow_corrected=use_corrected_replay, state_reader=state_reader)
    try:
        replay = select_replay(replay_pool, count=replay_count, seed=replay_seed,
                               new_images={member.image_sha256 for member in new},
                               new_pixels={member.pixel_sha256 for member in new})
    except CompositionError as exc:
        if excluded:
            raise CompositionError(f"{exc} Replay exclusions: {excluded[0]['reason']}") from exc
        raise
    chosen = [*new, *replay]
    if len(chosen) > MAX_MEMBERS:
        raise CompositionError("Full replay exceeds the composition capacity. Choose a sampled replay count.")
    population = merge_members(chosen)
    _assert_roles(chosen, reservations)
    if reserved_tests:
        index = ImageIndex(ref for scope, identifier in sorted(reserved_tests)
                           for ref in _references(_snapshot(scopes[scope], identifier), scope))
        descriptors = {}
        for fact in chosen:
            snap, member, _, origin = inputs[fact]
            key = snap.manifest.snapshot_id
            if key not in descriptors:
                descriptors[key] = {row.relative_path: row for row in snap.manifest.files}
            index.check(ImageReference(snap, descriptors[key][member.image_path],
                                       f"{fact.scope[:12]}/{origin['source_path']}"))
    if {items[0].role for items in population.values()} != {"train", "validation"}:
        raise CompositionError("The composition requires both training and validation examples.")

    @contextmanager
    def recheck():
        with ExitStack() as stack:
            source_scopes = {item.scope for item in new}
            source_scopes.update(pin["scope"] for fact in replay for pin in inputs[fact][3]["live_sources"])
            roots = [application.open_project(scope).project_root for scope in sorted(source_scopes)]
            for root in roots:
                stack.enter_context(dataset_guard(root))
            for root in roots:
                stack.enter_context(dataset_lifecycle_lock(root))
            _check_source_pins(application, (
                (inputs[fact][3]["contribution"], pin)
                for fact in chosen for pin in inputs[fact][3]["live_sources"]
            ), state_reader)
            current = [fact for scope in scopes.values()
                       for partition in partition_store.list_plans(scope) for fact in _facts(partition)]
            _assert_roles(chosen, current)
            yield

    partition_refs = [{"scope": scope, "partition_id": identifier}
                      for scope, identifier in sorted(partitions)]
    metadata = {
        "schema_version": 1, "kind": "adaptation", "task": task, "parent": parent,
        "created_at": max(inputs[fact][0].spec.created_at for fact in chosen),
        "sources": partition_refs, "replay": {"count": len(replay), "seed": replay_seed, "strategy": "parent_train_v2",
                                               "use_corrected": use_corrected_replay, "excluded": excluded},
        "contributions": [{"scope": scope, "kind": kind, "role": role_name, "source_members": count}
                          for (scope, kind, role_name), count in sorted(Counter(
                              (fact.scope, inputs[fact][3]["contribution"], fact.role) for fact in chosen
                          ).items())],
    }
    root = resolve_training_root(project=project)
    plan = training_plan_from_dict(entry["source"]["plan"])
    _assert_geometry((inputs[fact] for fact in chosen), plan, labels)
    test_snapshots = []
    for key in sorted(partitions):
        test_inputs = {}
        members = _load_selected(scopes[key[0]], partitions[key], None, test_inputs, task=task, labels=labels,
                                 required=False, state_reader=state_reader, role="test",
                                 snapshot=populations[key[0], partitions[key]["population_snapshot_id"]])
        _assert_geometry(test_inputs.values(), plan, labels)
        test_population = merge_members(members)
        _assert_roles(members, [*chosen, *reservations])
        test_metadata = {
            "schema_version": 1, "kind": "independent_test", "task": task,
            "created_at": next(iter(test_inputs.values()))[0].spec.created_at,
            "sources": [{"scope": key[0], "partition_id": key[1]}],
        }
        test = composition_snapshot.publish(root, metadata=test_metadata, labels=labels, population=test_population,
                                            inputs=test_inputs, recheck=nullcontext)
        test_snapshots.append({**test_metadata["sources"][0], "snapshot_id": test.manifest.snapshot_id})
    metadata["independent_tests"] = test_snapshots
    with lake._locked() as directory:
        current = lake._version(lake._read(directory), version_id)
        lake._verify_version(directory, current)
        if describe_parent(project.scope_id, current) != parent:
            raise CompositionError("The selected parent changed during preparation.")
        snapshot = composition_snapshot.publish(root, metadata=metadata, labels=labels, population=population,
                                                inputs=inputs, recheck=recheck)
    split, receipt = dataset_split_plan._split_from_verified_snapshot(snapshot, {
        "kind": "automatic", "algorithm_version": 1, "seed": 0, "validation_percent": 20,
    })
    return {**snapshot.response(), **split, "composition": receipt}



def assert_current_roles(project, receipt):
    """Recheck newer reservations when a composition is submitted or relaunched."""
    from core.storage import ApplicationStorage

    if receipt["kind"] != "adaptation" or receipt["parent"]["project_scope"] != project.scope_id:
        raise CompositionError("The composition belongs to a different training project.")
    application = ApplicationStorage.open(root_override=project.root.parents[2])
    scopes = {project.scope_id, *(source["scope"] for source in receipt["sources"])}
    reservations = [
        fact for scope in scopes for plan in partition_store.list_plans(application.open_project(scope))
        for fact in _facts(plan)
    ]
    members = [
        SourceMember(**{field: origin[field] for field in SourceMember.__dataclass_fields__ if field in origin})
        for row in receipt["members"].values() for origin in row["origins"]
    ]
    _assert_roles(members, reservations)


def _references(snapshot, scope):
    files = {item.relative_path: item for item in snapshot.manifest.files}
    receipt = composition_snapshot.read_receipt(snapshot)
    for member in snapshot.manifest.members:
        name = member.normalized_source_path
        if receipt:
            origin = receipt["members"][member.stable_image_id]["origins"][0]
            name = f'{origin["scope"][:12]}/{origin["source_path"]}'
        else:
            name = f"{scope[:12]}/{name}"
        yield ImageReference(snapshot, files[member.image_path], name)


def assert_independent_test(project, plan, snapshot):
    """Verify the run itself and every known registered or resumed ancestor."""
    test_receipt = composition_snapshot.read_receipt(snapshot)
    if test_receipt and test_receipt["kind"] != "independent_test":
        raise TestOverlap("An adaptation training composition cannot serve as an independent test.")
    references = []
    learned, _, _, _ = _ancestor_populations(
        project, ModelLake(project), None, None, include_replay=False, inputs={},
        initial_plan=plan.to_dict(), image_references=references,
    )
    groups = {group for row in learned for group in row.groups}
    candidate_groups = {}
    for partition in partition_store.list_plans(project):
        for row in _facts(partition):
            candidate_groups.setdefault(row.image_sha256, set()).update(row.groups)
    index = ImageIndex(references)
    for member, ref in zip(snapshot.manifest.members, _references(snapshot, project.scope_id), strict=True):
        known = set(candidate_groups.get(ref.descriptor.sha256, ()))
        if test_receipt:
            for origin in test_receipt["members"][member.stable_image_id]["origins"]:
                known.update(origin["groups"])
        if groups.intersection(known):
            raise TestOverlap(f"Training or validation acquisition group overlap: {ref.name}")
        index.check(ref)

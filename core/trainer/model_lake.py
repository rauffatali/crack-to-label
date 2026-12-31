"""Independent, project-owned custody of verified Trainer model versions."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import stat

from core.storage import ProjectStorage, ownership, paths
from . import training_run as domain, training_runtime as native
from . import training_run_paths as run_paths, training_workspace as workspace
from .checkpoint_identity import canonical_json, strict_json
from .training_initialization import (
    describe_parent, parent_of, tensor_of, weight_parent, validate_parent_output, validate_pinned_origin, version_identity,
)
from .training_output_broker import PUBLISHED_NAMES
from .training_run_store import TrainingRunStore
from .training_verified_output import open_verified_output


MAX_ARTIFACT_BYTES = 160 << 20
MAX_PROJECT_BYTES = 2 << 30
MAX_VERSIONS = 128
MAX_EVENTS = 512
MAX_REGISTRY_BYTES = 16 << 20
REGISTRY = "registry.json"
PENDING_REGISTRY = ".registry.pending"
PENDING_CHECKPOINT = ".checkpoint.pending"
_ARTIFACT = re.compile(r"[0-9a-f]{64}\.(?:pt|safetensors)\Z")
_ROLES = ("best", "last")


class ModelLakeError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _fail(code):
    raise ModelLakeError(code)


def _digest(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _artifact_name(source):
    digest = source["sha256"]
    if type(digest) is not str or domain._SHA.fullmatch(digest) is None:
        _fail("registry_invalid")
    return digest + ".pt"


def _file_operation(directory, action, source, target=None):
    directory.check()
    if directory.fd is None:
        args = (directory.path / source,)
        if target is not None:
            args += (directory.path / target,)
        action(*args)
        return
    if target is None:
        action(source, dir_fd=directory.fd)
    else:
        action(source, target, src_dir_fd=directory.fd, dst_dir_fd=directory.fd)
    os.fsync(directory.fd)


def _publish_windows(directory, pending, target, info, *, replace=False):
    from .training_process_windows import _open_relative_file, _rename_open_file
    directory.check()
    fd = _open_relative_file(directory.windows_handle, pending, os.O_RDONLY, delete=True)
    _rename_open_file(fd, target, (info.st_dev, info.st_ino), replace=replace)


def _remove_pending(directory, name):
    if paths.inspect_path(directory.path / name) is not None:
        with directory.file(name, os.O_RDONLY):
            pass
        _file_operation(directory, os.unlink, name)


def _verify_fd(directory, name, fd, source):
    before = directory.same_file(name, fd)
    expected = source["bytes"]
    if not 0 < expected <= MAX_ARTIFACT_BYTES or before.st_size != expected:
        _fail("artifact_invalid")
    digest = hashlib.sha256()
    remaining = expected
    while remaining:
        block = os.read(fd, min(1 << 20, remaining))
        if not block:
            _fail("artifact_invalid")
        remaining -= len(block)
        digest.update(block)
    after = directory.same_file(name, fd)
    if (run_paths._file_state(before) != run_paths._file_state(after)
            or os.read(fd, 1) or digest.hexdigest() != source["sha256"]):
        _fail("artifact_invalid")
    os.lseek(fd, 0, os.SEEK_SET)
    return after


def _inspect_artifact(directory, name, source):
    try:
        with directory.file(name, os.O_RDONLY) as fd:
            return _verify_fd(directory, name, fd, source)
    except (OSError, domain.TrainingRunError):
        _fail("artifact_invalid")


def _training_dataset_config(project, output, execution):
    """Recover only intentionally cleared input metadata from its committed publication."""
    key = "inputs/data.yaml"
    if key in output.rows or output.reclamation is None or not output.artifact_cleanup_state:
        return json.loads(output.read("inputs", "data.yaml", limit=1 << 20))

    from . import provider_dataset_publication as publication
    from .training_capacity import local_research
    from models.ultralytics.train.dataset_preparation import matches_preparation

    original = {name: (size, digest) for name, size, digest in output.reclamation[3]}
    expected = original.get(key)
    inputs = {name: (size, digest) for name, size, digest in execution["files"]}
    if expected is None or not 1 <= expected[0] <= 1 << 20 or inputs.get("data.yaml") != expected:
        _fail("training_source_unverified")
    try:
        dataset = publication.read_publication(project.provider_dataset_destination(), execution["publication_id"],
                                               include_assets=False)
        if dataset is None or publication.digest(dataset.manifest) != execution["manifest_sha256"]:
            _fail("training_source_unverified")
        manifest = json.loads(dataset.manifest)
        provenance = manifest["provenance"]
        if not matches_preparation(provenance, execution["plan"], local=local_research(execution)):
            _fail("training_source_unverified")
        classes = provenance["class_order"]
        if (type(classes) is not list or not 1 <= len(classes) <= 1000
                or [item["class_id"] for item in classes] != list(range(len(classes)))):
            _fail("training_source_unverified")
        config = {"train": "train.txt", "val": "validation.txt", "names": [item["label"] for item in classes]}
        encoded = publication.canonical(config)
        facts = {row["name"]: (row["size"], row["sha256"]) for row in manifest["files"]}
        if (len(encoded), publication.digest(encoded)) != expected or facts.get("data.yaml") != expected:
            _fail("training_source_unverified")
        return config
    except (publication.PublicationError, KeyError, TypeError, ValueError) as error:
        if isinstance(error, ModelLakeError):
            raise
        raise ModelLakeError("training_source_unverified") from error


@contextmanager
def capture_training(project, run_id, role):
    from models.ultralytics.train.model_support import resolve_model_target
    from .training_capacity import production_envelope
    from .training_plan import training_plan_from_dict

    store = TrainingRunStore.open(project=project)
    run = store.get(run_id).to_dict()
    if "evaluation" in run:
        _fail("training_source_required")
    with open_verified_output(store, run) as output:
        execution = output.execution(run)
        if execution is None or execution.get("artifact_policy", {}).get("schema_version") not in (4, 5):
            _fail("historical_checkpoint_unsupported")
        name = PUBLISHED_NAMES[role]
        identity = output.rows.get("artifacts/" + name)
        if identity is None:
            _fail("checkpoint_role_unavailable")
        size, digest = identity
        plan = training_plan_from_dict(run["plan"])
        target = resolve_model_target(plan.model_identity)
        try:
            validate_pinned_origin(run["plan"], target.resource_name, allow_tensor=True)
        except domain.TrainingRunError:
            _fail("training_source_unverified")
        if (execution["model"]["resource_name"] != target.resource_name
                or not 1 <= size <= production_envelope(target.resource_name).checkpoint):
            _fail("training_source_unverified")
        config = _training_dataset_config(project, output, execution)
        labels = config.get("names")
        if (type(labels) is not list or not 1 <= len(labels) <= 1000
                or any(type(label) is not str or not 1 <= len(label) <= 256 for label in labels)
                or len(set(labels)) != len(labels)):
            _fail("training_source_unverified")
        summary = domain._decode(output.read("artifacts", "summary.json", limit=16384))
        from models.ultralytics.train.staged_output import read_epoch_metrics, validate_checkpoint_epochs

        epochs = run["result"]["completed_epochs"]
        by_role = {item["role"] for item in output.artifacts()}
        if summary.get("schema_version") != 2 or summary.get("completed_epochs") != epochs:
            _fail("training_source_unverified")
        validate_parent_output(weight_parent(run["plan"]), summary.get("parent_checkpoint"), settings=run["plan"].get("research_settings"))
        checkpoint_epochs = summary["checkpoint_epochs"]
        validate_checkpoint_epochs(checkpoint_epochs, by_role.intersection(_ROLES), epochs)
        metrics = read_epoch_metrics(output.read("artifacts", "metrics.jsonl", limit=524288), epochs)
        checkpoint_epoch = checkpoint_epochs[role]
        source = {
            "run_id": run_id, "store_id": run["store_id"], "role": role, "sha256": digest, "bytes": size,
            "output_sha256": run["result"]["output_sha256"],
            "request_sha256": run["result"]["request_sha256"],
            "publication_id": execution["publication_id"], "manifest_sha256": execution["manifest_sha256"],
            "plan": run["plan"], "software": execution["software"], "classes": labels,
            "platform": run["launch"]["worker_identity"]["platform"],
            "execution_profile": execution.get("execution_profile") or "strict-linux-cpu-v1",
            "device": execution.get("accelerator", {}).get("device_uuid", "cpu"),
            "recipe_profile": execution["recipe_profile"],
            "train_images": {member: digest for member in plan.to_dict()["split_plan"]["train_member_ids"]
                             for name, _, digest in execution["files"] if name == member + ".png"},
            "epoch": checkpoint_epoch, "metrics": metrics[checkpoint_epoch - 1] if checkpoint_epoch else None,
            "effective_settings": summary.get("effective_settings"),
        }
        if len(source["train_images"]) != len(plan.to_dict()["split_plan"]["train_member_ids"]):
            _fail("training_source_unverified")
        yield source, lambda directory, pending: output.copy_checkpoint(role, directory, pending)


def _empty_registry(scope):
    paths.validate_scope_id(scope)
    return {"schema_version": 1, "scope": scope, "revision": 0,
            "versions": {}, "active": None, "baseline": None, "policy": None, "events": []}


def _capacity_summary(state=None, *, used=0, pending=0, artifact_count=0, orphan=0, metadata=0):
    return {"artifact_bytes": used, "pending_bytes": pending, "artifact_count": artifact_count,
            "limit_bytes": MAX_PROJECT_BYTES,
            "max_artifact_bytes": MAX_ARTIFACT_BYTES, "max_versions": MAX_VERSIONS,
            "max_revisions": MAX_EVENTS, "max_registry_bytes": MAX_REGISTRY_BYTES,
            "registry_bytes": metadata, "registry_bytes_remaining": max(0, MAX_REGISTRY_BYTES - metadata),
            "orphan_artifact_bytes": orphan, "revisions_remaining": MAX_EVENTS - (state or {}).get("revision", 0),
            "max_evaluations_per_version": 8}


def empty_snapshot(scope):
    """Noncreating inventory for a verified, not-yet-registered project scope."""
    state = _empty_registry(scope)
    return {**state, "capacity": _capacity_summary(state)}


class ModelLake:
    def __init__(self, project):
        if type(project) is not ProjectStorage:
            _fail("project_required")
        self.project = project
        self.root = project.root / "model-lake-v1"

    @contextmanager
    def _locked(self, *, create=False):
        self.project.trainer_root  # Revalidate the application and project markers.
        with native._pin(self.project.root) as project:
            if workspace._read(project, "project.json", 8192) != self.project.to_json().encode("utf-8"):
                _fail("project_binding_mismatch")
            if not create and paths.inspect_path(self.root) is None:
                yield None
                return
            with project.child(self.root.name, create=create, existing=True) as directory:
                if directory.identity["device"] != project.identity["device"]:
                    _fail("project_binding_mismatch")
                with ownership.initialization_lock(self.root, create=create, passive=not create):
                    directory.check()
                    yield directory
                    directory.check()

    def _empty(self):
        return _empty_registry(self.project.scope_id)

    def _read(self, directory):
        empty = self._empty()
        if directory is None:
            return empty
        if paths.inspect_path(self.root / REGISTRY) is None:
            with os.scandir(directory.fd if directory.fd is not None else directory.path) as entries:
                if any(entry.name not in {".storage.lock", PENDING_REGISTRY} for entry in entries):
                    _fail("registry_invalid")
            return empty
        try:
            raw = workspace._read(directory, REGISTRY, MAX_REGISTRY_BYTES)
            envelope = strict_json(raw)
            value = envelope["registry"]
            expected = set(empty)
            if value.get("schema_version") in (2, 3, 4):
                expected.add("intake")
            if (set(envelope) != {"registry", "commitment", "directory", "application"}
                    or set(value) != expected or envelope["commitment"] != _digest(value)
                    or envelope["application"] != self.project.to_dict()["application_id"]
                    or envelope["directory"] != directory.identity
                    or canonical_json(envelope) != raw or type(value["schema_version"]) is not int
                    or value["schema_version"] not in (1, 2, 3, 4)
                    or value["scope"] != self.project.scope_id
                    or type(value["revision"]) is not int
                    or type(value["events"]) is not list
                    or not 0 <= value["revision"] == len(value["events"]) <= MAX_EVENTS
                    or type(value["versions"]) is not dict or len(value["versions"]) > MAX_VERSIONS):
                _fail("registry_invalid")
            from .model_lake_registry import validate_state
            validate_state(self, value)
            return value
        except (ValueError, KeyError, TypeError, RecursionError, AttributeError) as error:
            if isinstance(error, ModelLakeError) and error.code == "evaluation_evidence_invalid":
                raise
            raise ModelLakeError("registry_invalid") from error

    def _commit(self, directory, state, action, **details):
        if state["revision"] >= MAX_EVENTS:
            _fail("registry_capacity")
        state["revision"] += 1
        state["events"].append({"revision": state["revision"], "action": action,
                                "at": datetime.now(timezone.utc).isoformat(), **details})
        from .model_lake_registry import validate_state

        try:
            validate_state(self, state)
        except (ValueError, KeyError, TypeError, RecursionError, AttributeError) as error:
            if isinstance(error, ModelLakeError) and error.code == "evaluation_evidence_invalid":
                raise
            raise ModelLakeError("registry_invalid") from error
        self._write_registry(directory, state)

    def _registry_bytes(self, directory, state):
        envelope = {"registry": state, "commitment": _digest(state), "directory": directory.identity,
                    "application": self.project.to_dict()["application_id"]}
        data = canonical_json(envelope)
        if len(data) > MAX_REGISTRY_BYTES:
            _fail("registry_capacity")
        return data

    def _write_registry(self, directory, state):
        data = self._registry_bytes(directory, state)
        _remove_pending(directory, PENDING_REGISTRY)
        workspace._write(directory, PENDING_REGISTRY, data)
        if workspace._read(directory, PENDING_REGISTRY, MAX_REGISTRY_BYTES) != data:
            _fail("registry_invalid")
        if os.name == "nt":
            with directory.file(PENDING_REGISTRY, os.O_RDONLY) as fd:
                info = os.fstat(fd)
            _publish_windows(directory, PENDING_REGISTRY, REGISTRY, info, replace=True)
        else:
            _file_operation(directory, os.replace, PENDING_REGISTRY, REGISTRY)

    def _capacity(self, directory, state=None):
        used = pending = artifact_count = orphan = metadata = 0
        known = {_artifact_name(item["source"]) for item in state["versions"].values()} if state is not None else None
        if known is not None:
            from .model_intake import artifact
            known.update(artifact(row) for row in state.get("intake", {}).values())
        if directory is not None:
            names = workspace._names(directory)
            if len(names) > MAX_VERSIONS + 4:
                _fail("registry_capacity")
            if REGISTRY in names:
                metadata = paths.inspect_path(self.root / REGISTRY).st_size
            for name in names - {".storage.lock", REGISTRY, PENDING_REGISTRY}:
                if name != PENDING_CHECKPOINT and _ARTIFACT.fullmatch(name) is None:
                    _fail("registry_invalid")
                info = paths.inspect_path(self.root / name)
                if info is None or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    _fail("artifact_invalid")
                if name == PENDING_CHECKPOINT:
                    pending = info.st_size
                else:
                    used += info.st_size
                    artifact_count += 1
                    if known is not None and name not in known:
                        orphan += info.st_size
        return _capacity_summary(state, used=used, pending=pending, artifact_count=artifact_count,
                                 orphan=orphan, metadata=metadata)

    def stage_weights(self, data, digest, *, name, revision, format="safetensors"):
        from .model_intake import stage
        return stage(self, data, digest, name, revision, format=format)

    def convert_weights(self, intake_id, model_digest, labels, *, revision):
        from .model_intake import convert
        return convert(self, intake_id, model_digest, labels, revision)

    def transfer(self, other, version, digest, *, source_revision, revision):
        from .model_intake import transfer
        return transfer(self, other, version, digest, source_revision, revision)

    def verify_intake(self, intake_id, *, revision):
        from .model_intake import artifact
        domain._sha(intake_id)
        with self._change(revision) as (directory, state):
            row = state.get("intake", {}).get(intake_id)
            if row is None:
                _fail("version_not_found")
            _inspect_artifact(directory, artifact(row), row)
            return row

    def _verified_intake(self, directory, state, intake_id):
        from .model_intake import artifact, TENSOR_ORIGINS

        domain._sha(intake_id)
        row = state.get("intake", {}).get(intake_id)
        if row is None:
            _fail("version_not_found")
        if row["origin"]["kind"] not in TENSOR_ORIGINS:
            _fail("evaluation_checkpoint_mismatch")
        _inspect_artifact(directory, artifact(row), row)
        return row

    def attach_intake(self, intake_id, run_id, *, revision):
        from .model_lake_evidence import capture_intake
        from .model_lake_registry import intake_evaluations

        domain._uuid(run_id)
        with self._change(revision) as (directory, state):
            row = self._verified_intake(directory, state, intake_id)
            entries = intake_evaluations(state, intake_id)
            for evidence_id, entry in entries.items():
                if entry["result"]["run_id"] == run_id:
                    return evidence_id
            if len(entries) >= 8:
                _fail("evidence_capacity")
            record = capture_intake(self.project, run_id, row)
            evidence_id = record["result"]["output_sha256"]
            if evidence_id in entries:
                _fail("evaluation_evidence_invalid")
            state["schema_version"] = max(3, state["schema_version"])
            self._commit(directory, state, "attach_intake_evaluation", intake_id=intake_id,
                         evaluation_id=evidence_id, run_id=run_id, entry=record)
            return evidence_id

    def intake_evidence(self, intake_id):
        from .model_lake_registry import intake_evaluations

        with self._locked() as directory:
            state = self._read(directory)
            self._verified_intake(directory, state, intake_id)
            return {key: {k: v for k, v in entry.items() if k != "proof"}
                    for key, entry in intake_evaluations(state, intake_id).items()}

    def imported_assessment(self, intake_id, intake_evidence_id, version_id, evidence_id, *, revision):
        from .model_lake_registry import intake_evaluations
        from .model_exposure import imported_assessment

        with self._change(revision) as (directory, state):
            row = self._verified_intake(directory, state, intake_id)
            first = intake_evaluations(state, intake_id).get(intake_evidence_id)
            if first is None:
                _fail("evaluation_required")
            child = self._version(state, version_id)
            self._verify_version(directory, child)
            second = self._evidence(child, evidence_id)
            return imported_assessment(self.project, state, row, first, child, second)

    def operational_preconditions(self):
        from . import operational_campaign as campaign, training_submission_store as submissions
        from .storage_resources import _run_state
        try:
            store=TrainingRunStore.open(project=self.project,inspect_pending=True)
        except domain.TrainingRunError as error:
            if error.code!="run_store_not_found":
                raise
            with self._locked() as directory:
                return campaign.preconditions(self._read(directory),[],[])
        with submissions.lease(store), self._locked() as directory:
            runs,receipts=_run_state(self.project,store)
            return campaign.preconditions(self._read(directory),runs,receipts)

    def begin_operational_campaign(self, *, intake_id, partition_id, preparation_id, criteria,
                                   settings, reviewed, independence_attested, reason, revision):
        from . import operational_campaign as campaign, training_submission_store as submissions

        store = TrainingRunStore.open(project=self.project, inspect_pending=True)
        with submissions.lease(store), self._change(revision) as (directory, state):
            row = self._verified_intake(directory, state, intake_id)
            return campaign.declare(self, directory, state, store, row, partition_id, preparation_id,
                                    criteria, settings, reviewed, independence_attested, reason)

    def operational_assessment(self, campaign_id, intake_evidence_id, version_id, evidence_id, *, revision):
        from . import operational_campaign as campaign, training_submission_store as submissions

        store = TrainingRunStore.open(project=self.project, inspect_pending=True)
        with submissions.lease(store), self._change(revision) as (directory, state):
            report, _ = campaign.live_assessment(self, directory, state, store, campaign_id,
                                                  intake_evidence_id, version_id, evidence_id)
            return report

    def adopt_operational(self, campaign_id, intake_evidence_id, version_id, evidence_id, assessment_id,
                          *, revision, reason, limitations_acknowledged):
        from . import operational_campaign as campaign, training_submission_store as submissions

        self._reason(reason)
        if limitations_acknowledged is not True:
            _fail("campaign_declaration_required")
        store = TrainingRunStore.open(project=self.project, inspect_pending=True)
        with submissions.lease(store), self._change(revision) as (directory, state):
            report, history = campaign.live_assessment(self, directory, state, store, campaign_id,
                                                       intake_evidence_id, version_id, evidence_id)
            if report["id"] != assessment_id:
                _fail("stale_assessment")
            if not report["eligible"]:
                _fail("operational_adoption_ineligible")
            item = self._version(state, version_id)
            # Adoption selects a version, not a loaded inference runner.
            self._activate(directory, state, item, campaign.ADOPTION, reason,
                           report=report, history=history, limitations_acknowledged=True)
            return {"revision": state["revision"], "selection": campaign.selection(state)}

    def close_operational_campaign(self, campaign_id, *, revision, reason):
        from . import operational_campaign as campaign, training_submission_store as submissions

        self._reason(reason)
        store = TrainingRunStore.open(project=self.project, inspect_pending=True)
        with submissions.lease(store), self._change(revision) as (directory, state):
            campaign.close(self, directory, state, store, campaign_id, reason)
            return {"revision": state["revision"], "campaign_id": campaign_id, "status": campaign.status(state)}

    def rollback_operational(self, *, revision, reason):
        from . import operational_campaign as campaign

        self._reason(reason)
        with self._change(revision) as (directory, state):
            current = campaign.selection(state)
            if not current or current["kind"] != "registered" or current["id"] != state["active"]:
                _fail("rollback_ineligible")
            record = campaign._record(state,current["campaign_id"])["campaign"]
            row = self._verified_intake(directory,state,record["anchor"]["id"])
            item = self._version(state,current["id"])
            item["status"] = "superseded"
            state["active"] = None
            self._commit(directory,state,campaign.ROLLBACK,campaign_id=record["id"],
                         version_id=item["id"],previous_active=item["id"],intake_id=row["id"],reason=reason)
            return {"revision":state["revision"], "selection":campaign.selection(state), "previous_version":item["id"]}

    def prospective(self, version_id, evidence_id):
        from .model_exposure import registered_assessment
        with self._locked() as directory:
            state = self._read(directory)
            comparison = self._comparison(directory, state, version_id, evidence_id)
            return registered_assessment(state, comparison)

    def snapshot(self):
        with self._locked() as directory:
            state = self._read(directory)
            return {**state, "capacity": self._capacity(directory, state)}

    def _version_id(self, source):
        return version_identity(self.project.scope_id, source["run_id"], source["role"],
                                source["output_sha256"], source["bytes"], source["sha256"])

    def register(self, run_id, role, *, name="", description=""):
        domain._uuid(run_id)
        if role not in _ROLES:
            _fail("checkpoint_role_required")
        if type(name) is not str or type(description) is not str or len(name) > 120 or len(description) > 2000:
            _fail("invalid_model_description")
        with self._locked(create=True) as directory:
            state = self._read(directory)
            for item in state["versions"].values():
                source = item["source"]
                if (source["run_id"], source["role"]) == (run_id, role):
                    _inspect_artifact(directory, _artifact_name(source), source)
                    if item["status"] == "unregistered":
                        self._verify_original(item)
                        if item["parent"] is not None:
                            self._version(state, item["parent"])
                        item["status"] = "candidate"
                        self._commit(directory, state, "reregister", version_id=item["id"])
                    return item
            if len(state["versions"]) + len(state.get("intake", {})) >= MAX_VERSIONS or state["revision"] >= MAX_EVENTS:
                _fail("registry_capacity")
            if state["revision"] == 0 and paths.inspect_path(self.root / REGISTRY) is None:
                self._write_registry(directory, state)
            _remove_pending(directory, PENDING_CHECKPOINT)
            pending = False
            try:
                capacity = self._capacity(directory)
                with capture_training(self.project, run_id, role) as (source, transfer):
                    if imported := tensor_of(source["plan"]):
                        from .model_intake import validate_anchor, artifact as intake_artifact
                        row = validate_anchor(state, imported)
                        _inspect_artifact(directory, intake_artifact(row), row)
                    parent = parent_of(source["plan"])
                    if parent is not None:
                        parent_item = self._version(state, parent["version_id"])
                        if describe_parent(self.project.scope_id, parent_item) != parent:
                            _fail("training_source_unverified")
                    artifact = _artifact_name(source)
                    if paths.inspect_path(self.root / artifact) is None:
                        if (capacity["artifact_bytes"] + source["bytes"] > MAX_PROJECT_BYTES
                                or capacity["artifact_count"] >= MAX_VERSIONS):
                            _fail("artifact_capacity")
                        if not 1 <= source["bytes"] <= MAX_ARTIFACT_BYTES:
                            _fail("artifact_capacity")
                        pending = True
                        transfer(directory, PENDING_CHECKPOINT)
                        _inspect_artifact(directory, PENDING_CHECKPOINT, source)
                    else:
                        _inspect_artifact(directory, artifact, source)
                if pending:
                    with directory.file(PENDING_CHECKPOINT, os.O_RDONLY) as fd:
                        info = _verify_fd(directory, PENDING_CHECKPOINT, fd, source)
                    if paths.inspect_path(self.root / artifact) is not None:
                        _fail("artifact_collision")
                    if os.name == "nt":
                        _publish_windows(directory, PENDING_CHECKPOINT, artifact, info)
                    else:
                        directory.publish(PENDING_CHECKPOINT, artifact, identity=native._identity(info))
                    _inspect_artifact(directory, artifact, source)
                version_id = self._version_id(source)
                item = {"id": version_id, "status": "candidate", "source": source,
                        "parent": parent["version_id"] if parent is not None else None,
                        "name": name, "description": description, "evaluations": {},
                        "created_at": datetime.now(timezone.utc).isoformat()}
                state["versions"][version_id] = item
                self._commit(directory, state, "register", version_id=version_id)
                return item
            finally:
                if pending:
                    _remove_pending(directory, PENDING_CHECKPOINT)

    def _version(self, state, version_id):
        if type(version_id) is not str or domain._SHA.fullmatch(version_id) is None:
            _fail("version_not_found")
        item = state["versions"].get(version_id)
        if item is None or item["status"] == "unregistered":
            _fail("version_not_found")
        return item

    @contextmanager
    def checkpoint(self, version_id):
        with self._locked() as directory:
            item = self._version(self._read(directory), version_id)
            with self._checkpoint(directory, item) as stream:
                yield stream

    @contextmanager
    def _checkpoint(self, directory, item):
        source = item["source"]
        name = _artifact_name(source)
        if item["status"] == "rejected":
            _fail("version_rejected")
        try:
            with directory.file(name, os.O_RDONLY) as fd:
                before = _verify_fd(directory, name, fd, source)
                with os.fdopen(os.dup(fd), "rb") as stream:
                    yield stream
                after = directory.same_file(name, fd)
                if run_paths._file_state(before) != run_paths._file_state(after):
                    _fail("artifact_invalid")
        except (OSError, domain.TrainingRunError):
            _fail("artifact_invalid")

    def tensor_initialization(self, intake_id, digest, *, model, classes, operation):
        from .training_initialization import describe_tensor
        from .model_intake import artifact, TENSOR_ORIGINS, graph_binding
        from models.ultralytics.train.model_support import resolve_model_target
        from models.ultralytics.train.tensor_weights import declarations, RESOURCE, inspect_layout, graph_spec
        from .training_capacity import production_envelope

        domain._sha(intake_id)
        domain._sha(classes)
        with self._locked() as directory:
            row = self._read(directory).get("intake", {}).get(intake_id)
            if row is None or row["origin"]["kind"] not in TENSOR_ORIGINS or row["sha256"] != digest:
                _fail("incompatible_tensor_source")
            graph = graph_binding(row)
            target = resolve_model_target(model)
            spec = graph_spec(model.model_digest)
            if graph is None:
                if row["bytes"] > 64 << 20 or target.resource_name != RESOURCE:
                    _fail("incompatible_tensor_source")
            elif (graph != {"model_digest":model.model_digest,"class_map_digest":classes,"blueprint":spec.blueprint}
                  or row["bytes"] > production_envelope(target.resource_name).checkpoint):
                _fail("incompatible_tensor_source")
            if row["origin"]["kind"] == "converted_tensor":
                source = row["origin"]["source"]
                _inspect_artifact(directory, artifact(source), source)
            name = artifact(row)
            with directory.file(name, os.O_RDONLY) as fd:
                before = _verify_fd(directory, name, fd, row)
                with os.fdopen(os.dup(fd), "rb") as stream:
                    data = stream.read(row["bytes"] + 1)
                if (len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != digest
                        or run_paths._file_state(before) != run_paths._file_state(directory.same_file(name, fd))):
                    _fail("artifact_invalid")
            try:
                declarations(data, classes, spec=spec)
                if inspect_layout(data) != row["origin"]["layout"]:
                    _fail("artifact_invalid")
                return describe_tensor(self.project.scope_id, row, model.model_digest, classes, operation), data
            except ValueError:
                _fail("incompatible_tensor_source")

    def registered_initialization(self, version_id, role, *, contents=False):
        with self._locked() as directory:
            item = self._version(self._read(directory), version_id)
            parent = describe_parent(self.project.scope_id, item)
            if parent["role"] != role:
                _fail("checkpoint_role_unavailable")
            with self._checkpoint(directory, item) as stream:
                if not contents:
                    return parent, None
                size = parent["checkpoint_bytes"]
                data = stream.read(size + 1)
                if len(data) != size or hashlib.sha256(data).hexdigest() != parent["checkpoint_sha256"]:
                    _fail("artifact_invalid")
                return parent, data

    @contextmanager
    def _change(self, revision):
        with self._locked() as directory:
            state = self._read(directory)
            if type(revision) is not int or state["revision"] != revision:
                _fail("stale_revision")
            if directory is None:
                _fail("version_not_found")
            yield directory, state

    def _verify_version(self, directory, item):
        if item["status"] == "rejected":
            _fail("version_rejected")
        source = item["source"]
        _inspect_artifact(directory, _artifact_name(source), source)

    @staticmethod
    def _reason(reason):
        if type(reason) is not str or not reason.strip() or len(reason) > 500:
            _fail("decision_reason_required")

    @staticmethod
    def _evidence(item, evidence_id):
        if type(evidence_id) is not str or evidence_id not in item["evaluations"]:
            _fail("evaluation_required")
        return item["evaluations"][evidence_id]

    def attach(self, version_id, run_id, *, revision):
        from .model_lake_science import evidence

        domain._uuid(run_id)
        with self._change(revision) as (directory, state):
            item = self._version(state, version_id)
            self._verify_version(directory, item)
            for evidence_id, entry in item["evaluations"].items():
                if entry["result"]["run_id"] == run_id:
                    return evidence_id
            if len(item["evaluations"]) >= 8:
                _fail("evidence_capacity")
            record = evidence(self.project, run_id, item["source"], version_id)
            evidence_id = record["result"]["output_sha256"]
            if evidence_id in item["evaluations"]:
                return evidence_id
            item["evaluations"][evidence_id] = record
            self._commit(directory, state, "attach_evaluation", version_id=version_id,
                         evaluation_id=evidence_id, run_id=run_id)
            return evidence_id

    def set_baseline(self, version_id, evidence_id, *, revision, replace, reason):
        self._reason(reason)
        with self._change(revision) as (directory, state):
            previous = state["baseline"]
            if replace is not (previous is not None):
                _fail("baseline_state_changed")
            item = self._version(state, version_id)
            self._verify_version(directory, item)
            self._require_legacy_selection(state,item)
            self._evidence(item, evidence_id)
            reference = {"version_id": version_id, "evaluation_id": evidence_id}
            if reference == previous:
                _fail("baseline_unchanged")
            state["baseline"] = reference
            self._commit(directory, state, "replace_baseline" if replace else "establish_baseline",
                         baseline=reference, previous_baseline=previous, reason=reason)
            return reference

    def set_policy(self, rules, *, revision):
        from .model_lake_science import validate_rules

        validate_rules(rules)
        with self._change(revision) as (directory, state):
            policy = {"schema_version": 1, "id": _digest(["model-lake-policy-v1", rules]),
                      "rules": rules}
            if policy == state["policy"]:
                return policy
            state["policy"] = policy
            self._commit(directory, state, "set_policy", policy=policy)
            return policy

    def _comparison(self, directory, state, version_id, evidence_id):
        from .model_lake_science import compare, evaluate_rules

        reference, policy = state["baseline"], state["policy"]
        if reference is None:
            _fail("baseline_required")
        if reference["version_id"] == version_id:
            _fail("distinct_candidate_required")
        baseline = self._version(state, reference["version_id"])
        candidate = self._version(state, version_id)
        if directory is not None:
            self._verify_version(directory, baseline)
            self._verify_version(directory, candidate)
        elif baseline["status"] == "rejected" or candidate["status"] == "rejected":
            _fail("registry_invalid")
        first = self._evidence(baseline, reference["evaluation_id"])
        second = self._evidence(candidate, evidence_id)
        comparability = compare(first["contract"], second["contract"],
                                baseline["source"]["train_images"], candidate["source"]["train_images"])
        outcomes = (evaluate_rules(first["observations"], second["observations"], policy["rules"])
                    if policy is not None and comparability["classification"] == "strict" else [])
        def imported_ancestry(item):
            seen = set()
            while item is not None:
                if tensor_of(item["source"].get("plan", {})):
                    return True
                parent = item.get("parent")
                if not parent:
                    return False
                if parent in seen:
                    _fail("registry_invalid")
                seen.add(parent)
                item = self._version(state, parent)

        eligible = (candidate["status"] == "candidate" and bool(outcomes)
                    and not any(imported_ancestry(item) for item in (baseline, candidate))
                    and all(row["outcome"] == "passed" for row in outcomes if row["rule"]["required"]))
        if eligible and directory is not None:
            from .model_exposure import legacy_origin
            from .training_continuation import recorded_source_run
            from .training_run_store import TrainingRunStore

            def resolve_run(source):
                store = TrainingRunStore.open(project=self.project)
                return recorded_source_run(store, source)["plan"]

            # Replay preserves historical decisions without requiring live run workspaces.
            if not all(legacy_origin(state, item["source"], resolve_run) for item in (baseline, candidate)):
                _fail("training_source_unverified")
        return {"baseline": reference, "candidate": version_id, "evaluation_id": evidence_id,
                "active": state["active"], "policy_id": policy["id"] if policy else None,
                "comparability": comparability, "outcomes": outcomes, "eligible": eligible}

    def assess(self, version_id, evidence_id, *, revision):
        with self._change(revision) as (directory, state):
            result = self._comparison(directory, state, version_id, evidence_id)
            report = {"revision": revision + 1, **result}
            report["id"] = _digest(["model-lake-assessment-v1", report])
            if report["eligible"]:
                probe = {**state, "revision": revision + 2, "events": [*state["events"],
                         {"revision": revision + 1, "action": "assess", "at": "0" * 32, "assessment": report},
                         {"revision": revision + 2, "action": "promote", "at": "0" * 32, "version_id": version_id,
                          "previous_active": state["active"], "reason": "\x00" * 500, "assessment_id": report["id"]}]}
                envelope = {"registry": probe, "commitment": "0" * 64, "directory": directory.identity,
                            "application": self.project.to_dict()["application_id"]}
                if revision + 2 > MAX_EVENTS or len(canonical_json(envelope)) + 32 > MAX_REGISTRY_BYTES:
                    _fail("promotion_capacity")
            self._commit(directory, state, "assess", assessment=report)
            return report

    def _activate(self, directory, state, item, action, reason, **details):
        self._verify_version(directory, item)
        previous = state["active"]
        version_id = item["id"]
        if previous == version_id:
            _fail("model_already_active")
        if previous is not None:
            state["versions"][previous]["status"] = "superseded"
        item["status"] = "active"
        state["active"] = version_id
        self._commit(directory, state, action, version_id=version_id, previous_active=previous,
                     reason=reason, **details)
        return item

    def promote(self, version_id, assessment_id, *, revision, reason):
        self._reason(reason)
        with self._change(revision) as (directory, state):
            report = state["events"][-1].get("assessment") if state["events"] else None
            if (report is None or report["id"] != assessment_id or report["candidate"] != version_id
                    or report["revision"] != revision):
                _fail("stale_assessment")
            expected = self._comparison(directory, state, version_id, report["evaluation_id"])
            if not expected["eligible"] or any(report[key] != value for key, value in expected.items()):
                _fail("promotion_ineligible")
            item = self._version(state, version_id)
            return self._activate(directory, state, item, "promote", reason, assessment_id=assessment_id)

    def _verify_original(self, item):
        source = item["source"]
        with capture_training(self.project, source["run_id"], source["role"]) as (current, _):
            if canonical_json(current) != canonical_json(source):
                _fail("training_source_unverified")

    @staticmethod
    def _can_unregister(state, item):
        version_id = item["id"]
        return (item["status"] == "candidate" and state["active"] != version_id
                and (state["baseline"] or {}).get("version_id") != version_id
                and not any(other["parent"] == version_id for other in state["versions"].values())
                and not any((event.get("baseline") or {}).get("version_id") == version_id
                            or (event.get("previous_baseline") or {}).get("version_id") == version_id
                            or (event["action"] == "human_loop_start" and event["baseline_id"] == version_id)
                            or (event["action"] == "human_loop_decide" and event["candidate_id"] == version_id)
                            or event.get("previous_active") == version_id
                            for event in state["events"]))

    def unregister(self, version_id, *, revision, check_runtime=lambda: None):
        """Withdraw an unused candidate without deleting custody or scientific history."""
        from . import training_submission_store as submissions
        from .storage_resources import _run_state, StorageResourceError

        # The submission lease serializes admission, preparation and history deletion.
        # Keep the same lock order as the storage services.
        store = TrainingRunStore.open(project=self.project, inspect_pending=True)
        with submissions.lease(store), self._change(revision) as (directory, state):
            item = self._version(state, version_id)
            if not self._can_unregister(state, item):
                _fail("unregister_ineligible")
            try:
                runs, receipts = _run_state(self.project, store)
            except StorageResourceError as error:
                raise ModelLakeError("unregister_dependency_unknown") from error
            for run in runs:
                parent = parent_of(run["plan"])
                if parent and parent["version_id"] == version_id:
                    _fail("unregister_dependency")
                if ((run.get("evaluation") or {}).get("model_version_id") == version_id
                        and run["state"] in {"CREATED", "STARTING", "RUNNING", "CANCEL_REQUESTED", "INTERRUPTED"}):
                    _fail("unregister_dependency")
            for record in receipts:
                intent = record["intent"]
                if ((intent.get("registered_parent") or {}).get("version_id") == version_id
                        or (intent.get("model_version_id") == version_id
                            and record["phase"] in {"accepted", "preparing"})):
                    _fail("unregister_dependency")
            self._verify_version(directory, item)
            self._verify_original(item)
            check_runtime()
            from .annotation_use import hold
            with hold(self.project, version_id, exclusive=True):
                item["status"] = "unregistered"
                self._commit(directory, state, "unregister", version_id=version_id)
            return item

    def reject(self, version_id, *, revision, reason):
        self._reason(reason)
        with self._change(revision) as (directory, state):
            item = self._version(state, version_id)
            if item["status"] != "candidate" or (state["baseline"] or {}).get("version_id") == version_id:
                _fail("rejection_ineligible")
            from .annotation_use import hold
            with hold(self.project, version_id, exclusive=True):
                item["status"] = "rejected"
                self._commit(directory, state, "reject", version_id=version_id, reason=reason)
            return item

    def _require_legacy_selection(self, state, item):
        from .model_exposure import legacy_origin
        from .training_continuation import recorded_source_run

        def resolve_run(source):
            return recorded_source_run(TrainingRunStore.open(project=self.project), source)["plan"]

        if not legacy_origin(state, item["source"], resolve_run):
            _fail("operational_adoption_required")

    def select(self, version_id, *, revision, reason):
        self._reason(reason)
        with self._change(revision) as (directory, state):
            item = self._version(state, version_id)
            if (item["status"] != "superseded" and (state["baseline"] or {}).get("version_id") != version_id):
                _fail("selection_ineligible")
            self._require_legacy_selection(state, item)
            return self._activate(directory, state, item, "select", reason)

    def rollback(self, version_id, *, revision, reason):
        self._reason(reason)
        with self._change(revision) as (directory, state):
            if state["active"] is None:
                _fail("rollback_ineligible")
            if version_id is None:
                for event in reversed(state["events"]):
                    if event["action"] in ("select", "promote", "rollback"):
                        version_id = event["previous_active"]
                        break
            if version_id is None:
                _fail("rollback_ineligible")
            item = self._version(state, version_id)
            if item["status"] != "superseded":
                _fail("rollback_ineligible")
            self._require_legacy_selection(state, item)
            return self._activate(directory, state, item, "rollback", reason)

    def get(self, version_id):
        with self._locked() as directory:
            return self._version(self._read(directory), version_id)

    def details(self, version_id):
        with self._locked() as directory:
            state = self._read(directory)
            item = self._version(state, version_id)
            source = item["source"]
            try:
                _inspect_artifact(directory, _artifact_name(source), source)
                verification = "verified"
            except ModelLakeError:
                verification = "missing_or_corrupted"
            history = [event for event in state["events"] if version_id in (
                event.get("version_id"), event.get("previous_active"), (event.get("baseline") or {}).get("version_id"),
                (event.get("previous_baseline") or {}).get("version_id"),
                (event.get("assessment") or {}).get("candidate"),
                event.get("baseline_id"), event.get("candidate_id"),
            )]
            evidence = {key: {field: value for field, value in entry.items() if field != "proof"}
                        for key, entry in item["evaluations"].items()}
            return {**item, "evaluations": evidence, "verification": verification, "history": history}

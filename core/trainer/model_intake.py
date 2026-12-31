"""Model Lake custody and immutable transfer ancestry."""

import hashlib
import os

from . import training_run as domain, training_runtime as native, training_workspace as workspace
from .model_lake import (
    MAX_ARTIFACT_BYTES, MAX_EVENTS, MAX_PROJECT_BYTES, MAX_VERSIONS, PENDING_CHECKPOINT, REGISTRY,
    _digest, _fail, _inspect_artifact, _publish_windows, _remove_pending, _verify_fd, paths,
)
from .training_initialization import describe_parent, parent_of, version_identity


TENSOR_ORIGINS = ("imported", "tensor_transfer", "graph_imported", "converted_tensor")


def graph_binding(row):
    """Return the versioned graph declaration, never an execution guarantee."""
    origin = row["origin"]
    for _ in range(6):
        if origin["kind"] in ("graph_imported", "converted_tensor"):
            return origin["graph"]
        if origin["kind"] != "tensor_transfer":
            return None
        origin = origin["source"]["origin"]
    _fail("registry_invalid")


def _validate_graph(graph):
    from models.ultralytics.train.tensor_weights import graph_spec
    domain._fields(graph, ("model_digest", "class_map_digest", "blueprint"))
    for value in graph.values():
        domain._sha(value)
    if graph_spec(graph["model_digest"]).blueprint != graph["blueprint"]:
        _fail("incompatible_tensor_source")


def _graph_from_data(data):
    from models.ultralytics.train.tensor_weights import _header, _graph_specs, declarations
    _, metadata, _ = _header(data)
    spec = next((item for item in _graph_specs().values() if item.resource == metadata.get("resource")), None)
    if spec is None:
        _fail("incompatible_tensor_source")
    graph = {"model_digest": spec.model_digest, "class_map_digest": metadata.get("class_map_digest"),
             "blueprint": spec.blueprint}
    _validate_graph(graph)
    declarations(data, graph["class_map_digest"], spec=spec)
    return graph


def artifact(row):
    return row["sha256"] + (".safetensors" if row["origin"]["kind"] in TENSOR_ORIGINS else ".pt")


def identity(scope, row):
    return _digest(["model-lake-intake-v1", scope, row["sha256"], row["bytes"], row["name"], row["origin"]])


def validate(scope, row, ancestors=()):
    if scope in ancestors:
        _fail("transfer_cycle")
    if len(ancestors) > 4:
        _fail("registry_invalid")
    domain._fields(row, ("id", "sha256", "bytes", "name", "origin"))
    domain._sha(row["sha256"])
    domain._integer(row["bytes"], 1, MAX_ARTIFACT_BYTES)
    if type(row["name"]) is not str or len(row["name"]) > 120 or row["name"] != row["name"].strip():
        _fail("invalid_model_description")
    origin = row["origin"]
    if origin["kind"] == "imported":
        domain._fields(origin, ("kind", "layout", "format"))
        domain._sha(origin["layout"])
        if origin["format"] != "ultralytics-safetensors-v1" or not row["name"]:
            _fail("unsupported_weights_format")
    elif origin["kind"] == "object_import":
        domain._fields(origin, ("kind", "format"))
        if origin["format"] != "torch-zip-inert-v1" or not row["name"]:
            _fail("unsupported_weights_format")
    elif origin["kind"] in ("graph_imported", "converted_tensor"):
        converted = origin["kind"] == "converted_tensor"
        domain._fields(origin, ("kind", "format", "layout", "graph", *(("source", "selected_role") if converted else ())))
        domain._sha(origin["layout"])
        _validate_graph(origin["graph"])
        if origin["format"] != "ultralytics-safetensors-v2" or not row["name"]:
            _fail("unsupported_weights_format")
        if converted:
            source = origin["source"]
            if source["origin"]["kind"] not in ("object_import", "transfer") or origin["selected_role"] not in ("model", "ema", "state_dict"):
                _fail("registry_invalid")
            validate(scope, source, ancestors)
            if source["origin"]["kind"] == "transfer":
                registered = source["origin"]["chain"][0]["source"]["plan"]
                if (registered["model_identity"]["model_digest"] != origin["graph"]["model_digest"]
                        or registered["split_plan"]["class_map_digest"] != origin["graph"]["class_map_digest"]):
                    _fail("incompatible_tensor_source")
    elif origin["kind"] == "tensor_transfer":
        domain._fields(origin, ("kind", "layout", "source_scope", "source_revision", "source_version", "source"))
        domain._sha(origin["source_scope"])
        domain._integer(origin["source_revision"], 1, MAX_EVENTS)
        source = origin["source"]
        validate(origin["source_scope"], source, (*ancestors, scope))
        if (source["origin"]["kind"] not in TENSOR_ORIGINS or source["id"] != origin["source_version"]
                or origin["layout"] != source["origin"]["layout"]
                or any(row[key] != source[key] for key in ("bytes", "sha256", "name"))):
            _fail("registry_invalid")
    elif origin["kind"] == "transfer":
        domain._fields(origin, ("kind", "source_scope", "source_version", "source_revision", "chain",
                                *(("exposure",) if "exposure" in origin else ())))
        domain._sha(origin["source_scope"])
        domain._sha(origin["source_version"])
        domain._integer(origin["source_revision"], 1, MAX_EVENTS)
        chain = origin["chain"]
        if (origin["source_scope"] == scope or type(chain) is not list or not 1 <= len(chain) <= MAX_VERSIONS
                or chain[0]["id"] != origin["source_version"] or chain[0]["source"]["sha256"] != row["sha256"]
                or chain[0]["source"]["bytes"] != row["bytes"]):
            _fail("registry_invalid")
        from .model_lake_registry import _source
        seen = set()
        for index, node in enumerate(chain):
            domain._fields(node, ("id", "source"))
            src = node["source"]
            _source(src)
            expected = version_identity(origin["source_scope"], src["run_id"], src["role"],
                                        src["output_sha256"], src["bytes"], src["sha256"])
            parent = (describe_parent(origin["source_scope"], chain[index + 1])
                      if index + 1 < len(chain) else None)
            if node["id"] != expected or expected in seen or parent_of(src["plan"]) != parent:
                _fail("registry_invalid")
            seen.add(expected)
        if "exposure" in origin:
            from .model_exposure import validate_transfer_exposure
            validate_transfer_exposure(chain,origin["exposure"])
    else:
        _fail("registry_invalid")
    if row["id"] != identity(scope, row):
        _fail("registry_invalid")


def validate_anchor(state, source):
    from .training_initialization import describe_tensor
    row = state.get("intake", {}).get(source["version_id"])
    if (row is None or source["operation"] != "adapt" or row["origin"]["kind"] not in TENSOR_ORIGINS
            or describe_tensor(state["scope"], row, source["model_digest"], source["class_map_digest"], "adapt") != source):
        _fail("training_source_unverified")
    return row


def stage(lake, data, digest, name, revision, format="safetensors"):
    from models.ultralytics.train.tensor_weights import inspect_layout

    if type(data) is not bytes or not 0 < len(data) <= MAX_ARTIFACT_BYTES:
        _fail("artifact_capacity")
    if hashlib.sha256(data).hexdigest() != digest:
        _fail("artifact_invalid")
    if format == "pt":
        # Opaque custody only. Conversion is a separate explicit decision.
        if not data.startswith(b"PK\x03\x04"):
            _fail("unsupported_weights_format")
        origin = {"kind":"object_import", "format":"torch-zip-inert-v1"}
    elif format in ("safetensors", "graph"):
        try:
            layout = inspect_layout(data)
            origin = {"kind": "imported", "format": "ultralytics-safetensors-v1", "layout": layout}
            if format == "graph":
                origin.update(kind="graph_imported", format="ultralytics-safetensors-v2", graph=_graph_from_data(data))
        except ValueError:
            _fail("unsupported_weights_format")
    else:
        _fail("unsupported_weights_format")
    return _store(lake, data, digest, name, revision, origin)


def convert(lake, intake_id, model_digest, labels, revision):
    from .model_lake import run_paths
    from models.ultralytics.train.checkpoint_tensors import extract
    from models.ultralytics.train.tensor_weights import graph_spec, inspect_layout

    domain._sha(intake_id)
    with lake._change(revision) as (directory, state):
        row = state.get("intake", {}).get(intake_id)
        if row is None or row["origin"]["kind"] not in ("object_import", "transfer"):
            _fail("incompatible_tensor_source")
        name = artifact(row)
        with directory.file(name, os.O_RDONLY) as fd:
            before = _verify_fd(directory, name, fd, row)
            with os.fdopen(os.dup(fd), "rb") as stream:
                raw = stream.read(row["bytes"] + 1)
            if (len(raw) != row["bytes"] or hashlib.sha256(raw).hexdigest() != row["sha256"]
                    or run_paths._file_state(before) != run_paths._file_state(directory.same_file(name, fd))):
                _fail("artifact_invalid")
    try:
        spec = graph_spec(model_digest)
        data, role = extract(raw, spec, labels)
        graph = _graph_from_data(data)
        origin = {"kind":"converted_tensor", "format":"ultralytics-safetensors-v2",
                  "layout":inspect_layout(data), "graph":graph, "source":row, "selected_role":role}
    except ValueError:
        _fail("unsupported_checkpoint_encoding")
    # Source is immutable. Destination revision is checked again after parsing.
    return _store(lake,data,hashlib.sha256(data).hexdigest(),row["name"] or spec.resource,revision,origin)


def transfer(lake, other, version, digest, source_revision, revision):
    if (type(other) is not type(lake) or other.project.scope_id == lake.project.scope_id
            or other.project.to_dict()["application_id"] != lake.project.to_dict()["application_id"]):
        _fail("project_binding_mismatch")
    data, name, origin = _capture(other, version, digest, source_revision)
    return _store(lake, data, digest, name, revision, origin)


def _capture(other, version, digest, source_revision):
    # Capture before locking the destination to avoid reciprocal transfer deadlocks.
    with other._locked() as directory:
        state = other._read(directory)
        if type(source_revision) is not int or state["revision"] != source_revision:
            _fail("stale_revision")
        if version in state.get("intake", {}):
            item = state["intake"][version]
            if item["origin"]["kind"] not in TENSOR_ORIGINS or item["sha256"] != digest:
                _fail("artifact_invalid")
            from .model_lake import run_paths
            from models.ultralytics.train.tensor_weights import inspect_layout
            name = artifact(item)
            with directory.file(name, os.O_RDONLY) as fd:
                before = _verify_fd(directory, name, fd, item)
                with os.fdopen(os.dup(fd), "rb") as stream:
                    data = stream.read(item["bytes"] + 1)
                if (len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != digest
                        or run_paths._file_state(before) != run_paths._file_state(directory.same_file(name, fd))
                        or inspect_layout(data) != item["origin"]["layout"]):
                    _fail("artifact_invalid")
            if item["origin"]["kind"] == "converted_tensor":
                source = item["origin"]["source"]
                _inspect_artifact(directory, artifact(source), source)
            origin = {"kind": "tensor_transfer", "layout": item["origin"]["layout"],
                      "source_scope": state["scope"], "source_version": version,
                      "source_revision": source_revision, "source": item}
            return data, item["name"], origin
        item = other._version(state, version)
        if item["source"]["sha256"] != digest:
            _fail("artifact_invalid")
        with other._checkpoint(directory, item) as stream:
            data = stream.read(item["source"]["bytes"] + 1)
        if len(data) != item["source"]["bytes"] or hashlib.sha256(data).hexdigest() != digest:
            _fail("artifact_invalid")
        chain = []
        node = item
        while node:
            chain.append({"id": node["id"], "source": node["source"]})
            node = other._version(state, node["parent"]) if node["parent"] else None
        from .model_exposure import capture_transfer_exposure
        exposure=capture_transfer_exposure(other.project,state,chain)
        origin = {"kind": "transfer", "source_scope": state["scope"], "source_version": version,
                  "source_revision": source_revision, "chain": chain, "exposure":exposure}
    return data, item["name"].strip(), origin


def _store(lake, data, digest, name, revision, origin):
    row = {"sha256": digest, "bytes": len(data), "name": name, "origin": origin}
    row["id"] = identity(lake.project.scope_id, row)
    validate(lake.project.scope_id, row)
    target = artifact(row)
    with lake._locked(create=True) as directory:
        state = lake._read(directory)
        intake = state.get("intake", {})
        if row["id"] in intake:
            _inspect_artifact(directory, target, row)
            return intake[row["id"]]
        if type(revision) is not int or revision != state["revision"]:
            _fail("stale_revision")
        if len(intake) + len(state["versions"]) >= MAX_VERSIONS or revision >= MAX_EVENTS:
            _fail("registry_capacity")
        if paths.inspect_path(lake.root / REGISTRY) is None:
            lake._write_registry(directory, state)
        _remove_pending(directory, PENDING_CHECKPOINT)
        capacity = lake._capacity(directory)
        state["schema_version"] = max(2, state["schema_version"])
        state.setdefault("intake", {})[row["id"]] = row
        event = {"revision": revision + 1, "action": "stage_weights", "at": "0"*32, "intake_id": row["id"]}
        lake._registry_bytes(directory, {**state, "revision": revision + 1, "events": [*state["events"], event]})
        if paths.inspect_path(lake.root / target) is None:
            if (capacity["artifact_bytes"] + len(data) > MAX_PROJECT_BYTES
                    or capacity["artifact_count"] >= MAX_VERSIONS):
                _fail("artifact_capacity")
            try:
                workspace._write(directory, PENDING_CHECKPOINT, data)
                with directory.file(PENDING_CHECKPOINT, os.O_RDONLY) as fd:
                    info = _verify_fd(directory, PENDING_CHECKPOINT, fd, row)
                if os.name == "nt":
                    _publish_windows(directory, PENDING_CHECKPOINT, target, info)
                else:
                    directory.publish(PENDING_CHECKPOINT, target, identity=native._identity(info))
            finally:
                _remove_pending(directory, PENDING_CHECKPOINT)
        _inspect_artifact(directory, target, row)
        lake._commit(directory, state, "stage_weights", intake_id=row["id"])
        return row

"""Inspect tensor headers and install an exact state into the pinned local graph."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import re

from core.trainer.checkpoint_identity import canonical_json, strict_json

_WIDTH = {"F32": 4, "F16": 2, "I64": 8}
_KEY = re.compile(r"model(?:\.[A-Za-z0-9_]+)+\Z")


BLUEPRINT = "405a3c302eb6096103a99af4d82c1d2d8b2bbff469a228c55aac944b2c19672a"
RESOURCE = "yolov8n.pt"
# Ordered SafeTensors offsets, keys, shapes and dtypes for the verified single-class graph.
DETECT_LAYOUT = "3aecd02bcb9e929c193a4ba36af28025f8c807f7424fc92d39241fcfda135fe1"


# Pins are the byte identities of the six installed Ultralytics 8.4.2
# graph definitions, never metadata supplied by an imported checkpoint.
_BLUEPRINTS = {
    ("yolov8", "detect"): ("v8/yolov8.yaml", BLUEPRINT),
    ("yolov8", "instance_segment"): ("v8/yolov8-seg.yaml", "8457a23855704d5e33bf4f08ae64c8bb325c519998918ed2222da8577db67ba5"),
    ("yolo11", "detect"): ("11/yolo11.yaml", "43d8a7c86acc77282ddf4966d6526e091e5b064c140ed4a6e4c0b68ecbc3784c"),
    ("yolo11", "instance_segment"): ("11/yolo11-seg.yaml", "74628efbc4d94d81ee74fa9021da75d4c073b5012f8c287f4f5582154c44cffb"),
    ("yolo26", "detect"): ("26/yolo26.yaml", "b1d1fa0c69eced64f9939536038bd8d697c32e72200b34187a767de431af7ef0"),
    ("yolo26", "instance_segment"): ("26/yolo26-seg.yaml", "88be1eb958c083c752ab4a0dfbbd7e54393412a4abb931818df087a90614aab8"),
}


@dataclass(frozen=True, slots=True)
class GraphSpec:
    model_digest: str
    resource: str
    task: str
    blueprint_path: str
    blueprint: str


@lru_cache(maxsize=1)
def _graph_specs():
    from types import MappingProxyType
    from .model_support import enumerate_ultralytics_model_targets, resolve_model_target
    specs = {}
    for model in enumerate_ultralytics_model_targets():
        target = resolve_model_target(model)
        path, digest = _BLUEPRINTS[(model.model_family, model.architecture_head)]
        specs[model.model_digest] = GraphSpec(model.model_digest, target.resource_name,
                                              target.task, path, digest)
    return MappingProxyType(specs)


def graph_spec(model_digest):
    try:
        return _graph_specs()[model_digest]
    except (KeyError, TypeError):
        raise ValueError("unsupported_tensor_graph") from None


def qualified_graph(spec, layout, *, classes=1):
    # Keep execution qualification separate from recognized graph semantics.
    # Only the existing single-class detection layout has native evidence.
    return (type(spec) is GraphSpec and graph_spec(spec.model_digest) == spec
            and spec.resource == RESOURCE and layout == DETECT_LAYOUT and type(classes) is int and classes == 1)


def adaptation_settings():
    return dict(schema_version=2, image_size=160, optimizer="AdamW", learning_rate_ppm=100,
                horizontal_flip_ppm=0, vertical_flip_ppm=0, degrees_ppm=0, translate_ppm=0,
                scale_ppm=0, mosaic_ppm=0, mixup_ppm=0, hsv_h_ppm=0, hsv_s_ppm=0,
                hsv_v_ppm=0, momentum_ppm=900000, weight_decay_ppm=500)


def tensor_recipe(plan):
    from core.trainer.training_capacity import SMOKE_RECIPE, TRUSTED_RESEARCH_RECIPE
    from core.trainer import training_run as domain

    if "research_settings" not in plan:
        return SMOKE_RECIPE
    if (canonical_json(plan["research_settings"]) != canonical_json(adaptation_settings())
            or plan["training_config"]["batch_size"] > 2):
        domain._fail("provider_preflight_failed")
    return TRUSTED_RESEARCH_RECIPE


def admits_training(resource, workload, settings, epochs, batch):
    from core.trainer.training_capacity import TRUSTED_RESEARCH_EPOCHS
    if resource not in {spec.resource for spec in _graph_specs().values()} or batch not in (1, 2):
        return False
    if workload == "smoke":
        return settings is None and 1 <= epochs <= 3
    return (workload == "research" and 1 <= epochs <= TRUSTED_RESEARCH_EPOCHS
            and canonical_json(settings) == canonical_json(adaptation_settings()))


def supports_training(row):
    import sys
    from core.trainer.model_intake import graph_binding, TENSOR_ORIGINS
    from core.trainer.training_capacity import production_envelope
    if sys.platform != "win32" or row["origin"]["kind"] not in TENSOR_ORIGINS:
        return False
    graph = graph_binding(row)
    if graph is None:
        return row["origin"]["layout"] == DETECT_LAYOUT
    return row["bytes"] <= production_envelope(graph_spec(graph["model_digest"]).resource).checkpoint


def inspect_layout(data):
    fields, _, _ = _header(data)
    return hashlib.sha256(canonical_json(["ultralytics-tensor-layout-v1", fields])).hexdigest()


def _header(data):
    size = int.from_bytes(data[:8], "little")
    if not 2 <= size <= 1 << 20 or data[8:9] != b"{" or len(data) <= size + 8:
        raise ValueError("unsupported_weights_format")
    fields = strict_json(data[8:8 + size])
    if type(fields) is not dict:
        raise ValueError("invalid_tensor_header")
    metadata = fields.pop("__metadata__", {})
    if type(metadata) is not dict or any(type(value) is not str for value in metadata.values()):
        raise ValueError("invalid_tensor_metadata")
    if not 1 <= len(fields) <= 8192:
        raise ValueError("tensor_count")
    spans = []
    for name, field in fields.items():
        if (len(name) > 256 or not _KEY.fullmatch(name) or type(field) is not dict
                or set(field) != {"dtype", "shape", "data_offsets"}):
            raise ValueError("invalid_tensor")
        dtype, shape, offsets = field["dtype"], field["shape"], field["data_offsets"]
        if (type(dtype) is not str or dtype not in _WIDTH or type(shape) is not list or len(shape) > 8
                or type(offsets) is not list or len(offsets) != 2 or any(type(n) is not int for n in offsets)):
            raise ValueError("invalid_tensor_layout")
        length = _WIDTH[dtype]
        for dimension in shape:
            if type(dimension) is not int or not 1 <= dimension <= len(data):
                raise ValueError("invalid_tensor_shape")
            length *= dimension
        start, end = offsets
        if end - start != length:
            raise ValueError("invalid_tensor_size")
        spans.append((start, end))
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("invalid_tensor_offset")
        cursor = end
    if cursor != len(data) - size - 8:
        raise ValueError("invalid_tensor_payload")
    return fields, metadata, size + 8


def declarations(data, classes, *, spec=None):
    _, metadata, _ = _header(data)
    expected = {"resource": RESOURCE if spec is None else spec.resource,
                "blueprint": BLUEPRINT if spec is None else spec.blueprint, "class_map_digest": classes}
    if metadata != expected:
        raise ValueError("incompatible_tensor_metadata")
    return expected


def validate_state(data, expected, specification, *, allow_half=False):
    fields, metadata, offset = _header(data)
    if metadata != expected or set(fields) != set(specification):
        raise ValueError("incompatible_tensor_state")
    for name, row in fields.items():
        target, shape = specification[name]
        if (row["shape"] != shape or not (row["dtype"] == target
                or allow_half and row["dtype"] == "F16" and target == "F32")):
            raise ValueError("incompatible_tensor_state")
    return fields, offset


def _validated_blueprint(data, labels, descriptor, framework):
    """Validate metadata and bytes before creating any graph."""

    from pathlib import Path
    from core.trainer.class_map_identity import class_map_digest

    spec = graph_spec(descriptor["model_digest"])
    if descriptor.get("schema_version") == 1 and not qualified_graph(spec, descriptor["layout"], classes=len(labels)):
        raise ValueError("unsupported_tensor_layout")
    from core.trainer.training_capacity import production_envelope
    if (descriptor.get("schema_version") not in (1,2) or not 1 <= len(labels) <= 1000
            or len(data) > production_envelope(spec.resource).checkpoint
            or descriptor["checkpoint_sha256"] != hashlib.sha256(data).hexdigest()
            or descriptor["checkpoint_bytes"] != len(data) or descriptor["blueprint"] != spec.blueprint
            or inspect_layout(data) != descriptor["layout"]
            or descriptor["class_map_digest"] != class_map_digest(labels)):
        raise ValueError("incompatible_tensor_source")
    expected = declarations(data, descriptor["class_map_digest"], spec=spec)
    source = Path(framework.__file__).parent / "cfg/models" / spec.blueprint_path
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec.blueprint or raw.count(b"nc: 80 ") != 1:
        raise ValueError("incompatible_blueprint")
    return spec, expected, raw, source.name


def install(data, labels, descriptor, framework, torch, private):
    """Construct only the installed graph in the dedicated worker."""
    from pathlib import Path

    spec, expected, raw, filename = _validated_blueprint(data, labels, descriptor, framework)
    graph = private / filename
    scaled = Path(spec.resource).with_suffix(".yaml").name
    if not private.is_absolute() or re.sub(r"(\d+)([nslmx])(.+)?$", r"\1\3", scaled) != graph.name:
        raise ValueError("ambiguous_blueprint_path")
    with graph.open("xb") as stream:
        stream.write(raw.replace(b"nc: 80 ", f"nc: {len(labels)} ".encode()))
    # Ultralytics 8.4.2 normalizes the entire supplied path, rather than
    # only its basename. Construct in the supervisor-owned private directory
    # of this dedicated worker so it sees only the controlled scaled name.
    # No checkpoint-controlled paths, package fallback or global patching.
    from contextlib import chdir
    with chdir(private):
        model = framework.YOLO(scaled, task=spec.task, verbose=False)
    # Restore the former absolute configuration references before training or
    # validation; the parsed model graph and scale are already in memory.
    absolute = str(private / scaled)
    model.cfg = model.model_name = absolute
    model.overrides["model"] = model.model.args["model"] = absolute
    model.model.yaml["yaml_file"] = absolute
    _install_values(model.model, data, expected, labels, torch, allow_half=descriptor["schema_version"]==2)
    # Ultralytics transfers weights into the trainer only for an initialized model.
    model.ckpt = {"model": model.model}
    return model


def _install_values(module, data, expected, labels, torch, *, allow_half=False):
    state = module.state_dict()
    types = {torch.float32: "F32", torch.int64: "I64"}
    specification = {key: (types[value.dtype], list(value.shape)) for key, value in state.items()}
    fields, offset = validate_state(data, expected, specification, allow_half=allow_half)
    tensors = {}
    for key, target in state.items():
        start, end = fields[key]["data_offsets"]
        buffer = bytearray(memoryview(data)[offset + start:offset + end])
        dtype = torch.float16 if fields[key]["dtype"] == "F16" else target.dtype
        tensor = torch.frombuffer(buffer, dtype=dtype).reshape(target.shape).to(dtype=target.dtype)
        if not torch.isfinite(tensor).all().item():
            raise ValueError("nonfinite_tensor")
        tensors[key] = tensor
    module.load_state_dict(tensors, strict=True)
    if any(not torch.equal(value, tensors[key]) for key, value in module.state_dict().items()):
        raise ValueError("tensor_installation_failed")
    module.names = dict(enumerate(labels))


def annotation_model(data, labels, descriptor, framework, torch):
    """Create the already-qualified graph without cwd changes or object deserialization.

    The only executable graph is installed, hash-pinned YAML; all checkpoint
    content is validated numeric tensors. This is separate from worker install.
    """
    import yaml
    from ultralytics.nn.tasks import DetectionModel, SegmentationModel
    spec, expected, raw, _ = _validated_blueprint(data, labels, descriptor, framework)
    config = yaml.safe_load(raw)
    config["scale"] = spec.resource.removesuffix(".pt").removesuffix("-seg")[-1]
    config["nc"] = len(labels)
    cls = SegmentationModel if spec.task == "segment" else DetectionModel
    model = cls(cfg=config, nc=len(labels), verbose=False)
    _install_values(model, data, expected, labels, torch, allow_half=descriptor["schema_version"]==2)
    return model.float().eval()

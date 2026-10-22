"""Inert YOLOv8 Nano detection preparation from sealed PNG/box snapshots only.

This format contract grants no framework execution support. Polygons, masks,
other model targets, and oriented/non-PNG images remain explicitly unsupported.
"""

from contextlib import ExitStack
import json

from core.trainer import geometry_policy
from core.trainer import materialized_snapshot as snapshots
from core.trainer import training_plan_builder as builder
from core.trainer import provider_dataset_publication as publication


def _capture(destination, snapshot):
    """Keep every consumed byte bound to its descriptor and retained directory."""
    publication.validate_destination(destination)
    descriptors = snapshot.manifest.files
    if (len(descriptors) > publication.MAX_FILES or
            sum(item.byte_size for item in descriptors) > publication.MAX_BYTES):
        publication._fail("publication_too_large")
    captured = {}
    with ExitStack() as pins:
        root = pins.enter_context(publication.native._pin(destination._root))
        if root.identity != destination._identity:
            publication._fail("invalid_destination")
        directory = root
        for component in ("snapshots", "v1", snapshot.manifest.snapshot_id):
            directory = pins.enter_context(directory.child(component))
        encoded_manifest = publication.read_file(directory, "manifest.json",
                                                 limit=publication.MAX_METADATA_BYTES)
        if encoded_manifest != publication.canonical(snapshot.manifest.to_dict()):
            publication._fail("snapshot_changed")
        members = pins.enter_context(directory.child("m"))
        for descriptor in descriptors:
            parts = descriptor.relative_path.split("/")
            if parts == ["spec.json"]:
                target, leaf = directory, "spec.json"
            elif (len(parts) == 3 and parts[0] == "m" and
                  publication._SHA.fullmatch(parts[1]) and
                  parts[2] in {"image.bin", "annotation.json"}):
                target = pins.enter_context(members.child(parts[1]))
                leaf = parts[2]
            else:
                publication._fail("unsafe_snapshot")
            encoded = publication.read_file(target, leaf)
            if (len(encoded) != descriptor.byte_size or
                    publication.digest(encoded) != descriptor.sha256):
                publication._fail("snapshot_changed")
            captured[descriptor.relative_path] = encoded
        if captured["spec.json"] != publication.canonical(snapshot.spec.to_dict()):
            publication._fail("snapshot_changed")
        publication.validate_destination(destination)
    return captured


def _target(wire):
    model = wire["model_identity"]
    if (model["provider_id"] != "ultralytics" or
            (model["model_family"], model["model_scale"], model["architecture_head"])
            != ("yolov8", "n", "detect") or
            wire["task_identity"]["task_kind"] != "object_detection" or
            wire["adapter_identity"]["adapter_id"] != "ultralytics-yolo-detection" or
            wire["adapter_identity"]["adapter_contract_version"] != 1 or
            wire["geometry_policy"]["policy_kind"] != "detection_boxes_and_polygon_envelopes"):
        publication._fail("unsupported_preparation_target")


@publication._errors
def prepare_detection_dataset(plan, *, destination):
    """Validate all inputs and derive all bytes before reserving any destination."""
    project = publication.validate_destination(destination)
    fresh = builder.revalidate_training_plan(plan, root=destination._root)
    wire = fresh.to_dict()
    _target(wire)
    snapshot = snapshots.load_materialized_snapshot(destination._root, wire["snapshot_id"])
    captured = _capture(destination, snapshot)
    classes = sorted(snapshot.spec.class_map, key=lambda item: item.class_id)
    if (not classes or [item.class_id for item in classes] != list(range(len(classes)))
            or len({item.label for item in classes}) != len(classes)):
        publication._fail("invalid_class_mapping")
    mapping = {item.label: item.class_id for item in classes}
    assets = []
    for member in snapshot.manifest.members:
        image_bytes = captured[member.image_path]
        annotation = snapshots.decode_json(captured[member.annotation_path])
        snapshots.validate_annotation(annotation, snapshot.spec, member, image_bytes)
        image = annotation["image"]
        semantics = annotation["semantics"]
        if (image["encoded_format"] != "PNG" or image["exif_orientation"] != 1 or
                semantics["polygons"] or semantics.get("coco_instance_groups")):
            publication._fail("unsupported_preparation_geometry")
        boxes = semantics["boxes"]
        converted = geometry_policy.convert_training_geometry_collection(
            fresh.geometry_policy, source_geometries=tuple(
                ("box_xyxy", item["geometry"]) for item in boxes),
            coordinate_frame=annotation["coordinate_frame"],
            image_width=image["width"], image_height=image["height"])
        lines = []
        seen = set()
        for item, (_, coordinates, _) in zip(boxes, converted):
            class_id = mapping[item["label"]]
            if item["instance_id"] in seen:
                publication._fail("duplicate_instance")
            seen.add(item["instance_id"])
            x1, y1, x2, y2 = coordinates
            width, height = image["width"], image["height"]
            values = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                      (x2 - x1) / width, (y2 - y1) / height)
            numbers = [float(value) for value in values]
            if (not all(0 <= value <= 1 for value in numbers) or
                    numbers[2] <= 0 or numbers[3] <= 0):
                publication._fail("invalid_normalized_geometry")
            # Seventeen significant digits round-trip binary64 without truncation.
            lines.append(str(class_id) + " " + " ".join(format(v, ".17g") for v in numbers))
        assets.extend(((member.stable_image_id + ".png", image_bytes),
                       (member.stable_image_id + ".txt",
                        ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8"))))
    split = wire["split_plan"]
    for name, key in (("train.txt", "train_member_ids"),
                      ("validation.txt", "validation_member_ids")):
        assets.append((name, ("\n".join("./" + value + ".png" for value in split[key])
                              + "\n").encode("ascii")))
    # JSON is a strict YAML subset; all paths are relative to this dataset root.
    assets.append(("data.yaml", publication.canonical({
        "train": "train.txt", "val": "validation.txt", "names": [c.label for c in classes]})))
    provenance = {"plan": wire, "class_order": [item.to_dict() for item in classes],
                  "preparation_contract": "yolov8-n-detect-png-boxes-v1"}
    assets = tuple(sorted(assets))
    publication_id = publication.digest(publication.canonical({
        "scope_id": project.scope_id, "provenance": provenance,
        "files": [[name, publication.digest(data)] for name, data in assets]}))
    # Revalidation is deliberately before publication admission; no run is created.
    if builder.revalidate_training_plan(plan, root=destination._root).to_dict() != wire:
        publication._fail("snapshot_changed")
    return publication.publish(destination, publication_id, provenance=provenance, assets=assets)

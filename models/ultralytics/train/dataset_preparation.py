"""Deterministic YOLO labels from sealed, unrotated PNG vector annotations."""

from contextlib import ExitStack, contextmanager
from functools import partial
import json

from core.trainer import geometry_policy
from core.trainer import materialized_snapshot as snapshots
from core.trainer import training_plan_builder as builder
from core.trainer import provider_dataset_publication as publication
from . import model_support
from core.trainer.model_identity import training_model_identity_from_dict


@contextmanager
def _capture(destination, snapshot, *, research=False):
    """Keep every consumed byte bound to its descriptor and retained directory."""
    publication.validate_destination(destination)
    descriptors = {item.relative_path: item for item in snapshot.manifest.files}
    limit = publication.RESEARCH_BYTES if research else publication.MAX_BYTES
    files = publication.RESEARCH_FILES if research else publication.MAX_FILES
    if len(descriptors) > files or sum(item.byte_size for item in descriptors.values()) > limit:
        publication._fail("publication_too_large")
    with ExitStack() as pins:
        root = pins.enter_context(publication.native._pin(destination._root))
        if root.identity != destination._identity:
            publication._fail("invalid_destination")
        directory = root
        for component in ("snapshots", "v1", snapshot.manifest.snapshot_id):
            directory = pins.enter_context(directory.child(component))
        expected_manifest = publication.canonical(snapshot.manifest.to_dict())
        encoded_manifest = publication.read_file(directory, "manifest.json", limit=len(expected_manifest))
        if encoded_manifest != expected_manifest:
            publication._fail("snapshot_changed")
        members = pins.enter_context(directory.child("m"))
        def capture(path):
            descriptor = descriptors[path]
            parts = path.split("/")
            if parts == ["spec.json"]:
                encoded = publication.read_file(directory, "spec.json", limit=descriptor.byte_size)
            elif (len(parts) == 3 and parts[0] == "m" and
                  publication._SHA.fullmatch(parts[1]) and
                  parts[2] in {"image.bin", "annotation.json"}):
                with members.child(parts[1]) as child:
                    encoded = publication.read_file(child, parts[2], limit=descriptor.byte_size)
            else:
                publication._fail("unsafe_snapshot")
            if (len(encoded) != descriptor.byte_size or
                    publication.digest(encoded) != descriptor.sha256):
                publication._fail("snapshot_changed")
            return encoded

        if capture("spec.json") != publication.canonical(snapshot.spec.to_dict()):
            publication._fail("snapshot_changed")
        yield capture, descriptors
        publication.validate_destination(destination)


def _target(wire, head="detect"):
    model = wire["model_identity"]
    model_support.resolve_model_target(training_model_identity_from_dict(model))
    segment = head == "instance_segment"
    if (model["architecture_head"] != head or
            wire["task_identity"]["task_kind"] != ("instance_segmentation" if segment else "object_detection") or
            wire["adapter_identity"]["adapter_id"] != ("ultralytics-yolo-segmentation" if segment else "ultralytics-yolo-detection") or
            wire["adapter_identity"]["adapter_contract_version"] != 1 or
            wire["geometry_policy"]["policy_kind"] != ("instance_polygons_only" if segment else "detection_boxes_and_polygon_envelopes")):
        publication._fail("unsupported_preparation_target")


@publication._errors
def prepare_detection_dataset(plan, *, destination, reuse=False, research=False, include_assets=True,
                              progress=None, resume=False, submission_id=None, recorded_id=None):
    return _prepare_dataset(plan, destination=destination, head="detect", reuse=reuse, research=research,
                            include_assets=include_assets, progress=progress, resume=resume,
                            submission_id=submission_id, recorded_id=recorded_id)


@publication._errors
def prepare_segmentation_dataset(plan, *, destination, reuse=False, research=False, include_assets=True,
                                 progress=None, resume=False, submission_id=None, recorded_id=None):
    return _prepare_dataset(plan, destination=destination, head="instance_segment", reuse=reuse, research=research,
                            include_assets=include_assets, progress=progress, resume=resume,
                            submission_id=submission_id, recorded_id=recorded_id)


def serialize_labels(plan, annotation, mapping):
    """Preserve each validated vector instance; never approximate masks or groups."""
    image, semantics = annotation["image"], annotation["semantics"]
    if (image["encoded_format"] != "PNG" or image["exif_orientation"] != 1
            or semantics.get("coco_instance_groups") or set(semantics) - {"boxes", "polygons", "coco_instance_groups"}):
        publication._fail("unsupported_preparation_geometry")
    segment = plan.model_identity.architecture_head == "instance_segment"
    boxes = semantics["boxes"]
    if segment:
        # A box paired to the same named polygon may repeat its exact envelope.
        polygons = {item["instance_id"]: item for item in semantics["polygons"]}
        paired = set()
        for box in boxes:
            identity = box["instance_id"]
            polygon = polygons.get(identity)
            if not identity or identity in paired or polygon is None or box["label"] != polygon["label"]:
                publication._fail("unsupported_preparation_geometry")
            points = polygon["geometry"]
            if (not points or any(len(point) != 2 for point in points)
                    or box["geometry"] != [min(p[0] for p in points), min(p[1] for p in points),
                                          max(p[0] for p in points), max(p[1] for p in points)]):
                publication._fail("unsupported_preparation_geometry")
            paired.add(identity)
        boxes = ()
    items = tuple((item, "box_xyxy") for item in boxes) + tuple(
        (item, "polygon_ring") for item in semantics["polygons"])
    converted = geometry_policy.convert_training_geometry_collection(
        plan.geometry_policy, source_geometries=tuple((kind, item["geometry"]) for item, kind in items),
        coordinate_frame=annotation["coordinate_frame"], image_width=image["width"], image_height=image["height"])
    lines, seen = [], set()
    for (item, _), (_, coordinates, _) in zip(items, converted):
        class_id = mapping[item["label"]]
        if type(class_id) is not int or not 0 <= class_id < len(mapping):
            publication._fail("invalid_class_mapping")
        if item["instance_id"] in seen:
            publication._fail("duplicate_instance")
        seen.add(item["instance_id"])
        width, height = image["width"], image["height"]
        if segment:
            numbers = [float(v / (width if k == 0 else height)) for point in coordinates for k, v in enumerate(point)]
        else:
            x1, y1, x2, y2 = coordinates
            numbers = [float(v) for v in ((x1+x2)/(2*width), (y1+y2)/(2*height),
                                         (x2-x1)/width, (y2-y1)/height)]
        if not all(0 <= v <= 1 for v in numbers):
            publication._fail("invalid_normalized_geometry")
        lines.append(str(class_id) + " " + " ".join(format(v, ".17g") for v in numbers))
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def _member_assets(plan, snapshot, members, mapping, capture, descriptors, *, excluded=()):
    for member in members:
        image_bytes = capture(member.image_path)
        annotation = snapshots.decode_json(capture(member.annotation_path))
        snapshots.validate_annotation(annotation, snapshot.spec, member, image_bytes)
        descriptor = descriptors[member.image_path]
        if descriptor.sha256 in excluded:
            publication._fail("evaluation_dataset_overlap")
        yield member.stable_image_id + ".png", publication.AssetSource(
            descriptor.byte_size, descriptor.sha256, partial(capture, member.image_path))
        yield member.stable_image_id + ".txt", serialize_labels(plan, annotation, mapping)


def _publish_dataset(destination, scope, provenance, assets, *, research, reuse, include_assets,
                     progress=None, resume=False, submission_id=None, recorded_id=None):
    assets = tuple(sorted(assets))
    publication_id = publication.digest(publication.canonical({
        "scope_id": scope, "provenance": provenance,
        "files": [[name, publication.asset_fact(asset)[1]] for name, asset in assets]}))
    if submission_id is not None or recorded_id is not None:
        if submission_id is None or progress is None:
            publication._fail("invalid_assets")
        publication_id = publication.publication_for_submission(
            destination, publication_id, submission_id=submission_id, recorded_id=recorded_id,
            provenance=provenance, assets=assets)
    notify = partial(progress, publication_id) if progress is not None else None
    if notify is not None:
        notify(0, len(assets))
    try:
        committed = publication.publish(destination, publication_id, provenance=provenance, assets=assets,
                                        research=research, include_assets=include_assets, progress=notify,
                                        resumable=notify is not None, resume=resume)
    except publication.PublicationError as error:
        if not reuse or error.code != "publication_conflict":
            raise
        committed = publication.read_publication(destination, publication_id, expected_assets=assets,
                                                 include_assets=include_assets)
    if committed is None or json.loads(committed.manifest)["provenance"] != provenance:
        publication._fail("publication_conflict")
    if notify is not None:
        notify(len(assets), len(assets), ready=True)
    return committed


def _prepare_dataset(plan, *, destination, head, reuse, research, include_assets, progress, resume,
                     submission_id, recorded_id):
    """Validate a member at a time before reserving the immutable publication."""
    project = publication.validate_destination(destination)
    fresh, snapshot = builder._revalidate_with_snapshot(plan, root=destination._root)
    wire = fresh.to_dict()
    _target(wire, head)
    classes = sorted(snapshot.spec.class_map, key=lambda item: item.class_id)
    if (not classes or [item.class_id for item in classes] != list(range(len(classes)))
            or len({item.label for item in classes}) != len(classes)):
        publication._fail("invalid_class_mapping")
    mapping = {item.label: item.class_id for item in classes}
    split = wire["split_plan"]
    assets = []
    for name, key in (("train.txt", "train_member_ids"),
                      ("validation.txt", "validation_member_ids")):
        assets.append((name, ("\n".join("./" + value + ".png" for value in split[key])
                              + "\n").encode("ascii")))
    # JSON is a strict YAML subset; all paths are relative to this dataset root.
    assets.append(("data.yaml", publication.canonical({
        "train": "train.txt", "val": "validation.txt", "names": [c.label for c in classes]})))
    provenance = {"plan": wire, "class_order": [item.to_dict() for item in classes],
                  "preparation_contract": "ultralytics-png-vectors-v1"}
    reader = _capture(destination, snapshot, research=True) if research else _capture(destination, snapshot)
    with reader as (capture, descriptors):
        assets.extend(_member_assets(fresh, snapshot, snapshot.manifest.members, mapping, capture, descriptors))
        return _publish_dataset(destination, project.scope_id, provenance, assets, research=research,
                                reuse=reuse, include_assets=include_assets, progress=progress, resume=resume,
                                submission_id=submission_id, recorded_id=recorded_id)


@publication._errors
def prepare_independent_dataset(plan, *, project, snapshot_id, source_dataset, research=False):
    """Seal an approved evaluation-only snapshot under the same project authority."""
    destination = project.provider_dataset_destination()
    snapshot = snapshots.load_materialized_snapshot(destination._root, snapshot_id)
    classes = sorted(snapshot.spec.class_map, key=lambda item: item.class_id)
    source = json.loads(source_dataset.manifest)
    if [item.to_dict() for item in classes] != source["provenance"]["class_order"]:
        publication._fail("invalid_class_mapping")
    members = tuple(sorted(snapshot.manifest.members, key=lambda item: item.stable_image_id))
    if not 1 <= len(members) <= (95 if research else 62):
        publication._fail("publication_too_large")
    held_out = {item.stable_image_id for item in members}
    source_ids = set(plan.split_plan.to_dict()["train_member_ids"]) | set(plan.split_plan.to_dict()["validation_member_ids"])
    source_images = {row["sha256"] for row in source["files"] if row["name"] in {
        member + ".png" for member in source_ids}}
    if held_out & source_ids or len(source_images) == 0:
        publication._fail("evaluation_dataset_overlap")
    mapping = {item.label: item.class_id for item in classes}
    assets = [("train.txt", b""),
              ("validation.txt", ("\n".join(f"./{item.stable_image_id}.png" for item in members)
                                  + "\n").encode("ascii")),
              ("data.yaml", publication.canonical({"train": "train.txt", "val": "validation.txt",
                                                   "names": [item.label for item in classes]}))]
    selection = {"snapshot_id": snapshot_id, "member_ids": sorted(held_out)}
    provenance = {"plan": plan.to_dict(), "class_order": [item.to_dict() for item in classes],
                  "preparation_contract": "ultralytics-independent-png-vectors-v1",
                  "selection": selection, "source_publication_id": source_dataset.publication_id}
    with _capture(destination, snapshot, research=research) as (capture, descriptors):
        assets.extend(_member_assets(plan, snapshot, members, mapping, capture, descriptors, excluded=source_images))
        dataset = _publish_dataset(destination, project.scope_id, provenance, assets, research=research,
                                   reuse=True, include_assets=True)
    return dataset, selection

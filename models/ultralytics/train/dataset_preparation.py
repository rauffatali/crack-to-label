"""Deterministic YOLO labels from sealed annotations in the EXIF-corrected pixel frame."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
import json
import math

from core.trainer import geometry_policy, preparation_diagnostics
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
    limit,files=publication.publication_limits(research)
    if len(descriptors) > files:
        raise preparation_diagnostics.with_failure(publication.PublicationError("publication_too_large"),
            "file_count", required_count=len(descriptors), limit_count=files) from None
    total_bytes = sum(item.byte_size for item in descriptors.values())
    if total_bytes > limit:
        raise preparation_diagnostics.with_failure(publication.PublicationError("publication_too_large"),
            "dataset_size", required_bytes=total_bytes, limit_bytes=limit) from None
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
                              progress=None, resume=False, submission_id=None, recorded_id=None, stage_progress=None):
    return _prepare_dataset(plan, destination=destination, head="detect", reuse=reuse, research=research,
                            include_assets=include_assets, progress=progress, resume=resume,
                            submission_id=submission_id, recorded_id=recorded_id, stage_progress=stage_progress)


@publication._errors
def prepare_segmentation_dataset(plan, *, destination, reuse=False, research=False, include_assets=True,
                                 progress=None, resume=False, submission_id=None, recorded_id=None, stage_progress=None):
    return _prepare_dataset(plan, destination=destination, head="instance_segment", reuse=reuse, research=research,
                            include_assets=include_assets, progress=progress, resume=resume,
                            submission_id=submission_id, recorded_id=recorded_id, stage_progress=stage_progress)


def _geometry_failure(detail, code="unsupported_preparation_geometry"):
    error = publication.PublicationError(code)
    error.preparation_geometry_detail = detail
    raise error from None


def _singleton_groups(semantics):
    """Accept only a bijection between COCO objects and individual rings.

    A nonzero instance ID is explicit identity; zero is the snapshot's
    sentinel for an unavailable sidecar identity. Never group by zero.
    """
    groups = semantics.get("coco_instance_groups", [])
    if not groups:
        return False
    if type(groups) is not list or any(
            type(group) is not dict or set(group) != {"label", "rings"}
            or type(group["rings"]) is not list or len(group["rings"]) != 1
            for group in groups):
        _geometry_failure("COCO instance groups must contain exactly one polygon ring per object.")
    expected = Counter((item["label"], publication.canonical(item["geometry"]))
                       for item in semantics["polygons"])
    actual = Counter((group["label"], publication.canonical(group["rings"][0]))
                     for group in groups)
    if expected != actual or any(count != 1 for count in actual.values()):
        _geometry_failure("COCO instance groups do not uniquely match the recorded polygon rings.")
    return True


def _paired_representations(boxes, polygons, image):
    """Prove redundant representations for singleton COCO objects.

    The sealed snapshot has already validated canonical polygon identity.
    Legacy COCO exports can pair integral boxes with fractional polygon
    extrema up to one pixel apart. This tolerance applies only to integral
    boxes paired by singleton COCO grouping or stable sidecar identities.
    Any missing or ambiguous pair fails closed; retain the actual approved
    geometry for the selected task.
    """
    if len(boxes) != len(polygons):
        _geometry_failure("The redundant representations contain different numbers of boxes and polygons.")
    for items in (boxes, polygons):
        identities = [item["instance_id"] for item in items if item["instance_id"]]
        if len(identities) != len(set(identities)):
            _geometry_failure("A nonzero instance ID occurs more than once in the same geometry representation.", "duplicate_instance")

    for box in boxes:
        # Reuse the canonical box converter rather than silently allowing a
        # malformed redundant box to pass segmentation preparation.
        geometry_policy.convert_training_geometry(
            geometry_policy.create_training_geometry_policy(
                policy_kind="detection_boxes_and_polygon_envelopes"),
            source_kind="box_xyxy", geometry=box["geometry"],
            coordinate_frame="exif_transposed_pixels",
            image_width=image["width"], image_height=image["height"])

    envelopes = []
    for polygon in polygons:
        points = geometry_policy._ring_coordinates(polygon["geometry"])
        if any(not (0 <= x <= image["width"] and 0 <= y <= image["height"]) for x, y in points):
            _geometry_failure("A polygon used for box matching has vertices outside the image.")
        envelope = (min(p[0] for p in points), min(p[1] for p in points),
                    max(p[0] for p in points), max(p[1] for p in points))
        if envelope[0] >= envelope[2] or envelope[1] >= envelope[3]:
            _geometry_failure("A polygon used for box matching has a nonpositive envelope extent.")
        envelopes.append(envelope)

    # Complete, unique matching in both directions; do not use row order,
    # nearest-neighbor assignment, or an arbitrary tie break.
    used = set()
    for polygon, envelope in zip(polygons, envelopes):
        candidates = []
        for index, box in enumerate(boxes):
            if box["label"] != polygon["label"]:
                continue
            bi, pi = box["instance_id"], polygon["instance_id"]
            if bi and pi and bi != pi:
                continue
            coordinates = box["geometry"]
            if len(coordinates) != 4:
                _geometry_failure("A redundant box does not have four coordinates.")
            tolerance = 1 if all(float(v).is_integer() for v in coordinates) else 0
            if all(abs(a-b) <= tolerance for a,b in zip(coordinates,envelope)):
                candidates.append(index)
        if len(candidates) != 1 or candidates[0] in used:
            _geometry_failure("A polygon does not have a unique, unused matching box with compatible label, identity and envelope.")
        used.add(candidates[0])
    if len(used) != len(boxes):
        _geometry_failure("Not every redundant box has a matching polygon.")


def _border_coordinate(value, limit):
    """Correct only one representable floating-point step past a pixel boundary."""
    value = geometry_policy._coordinate(value)
    if value == math.nextafter(0., -math.inf):
        return 0.
    if value == math.nextafter(float(limit), math.inf):
        return float(limit)
    return value


def _derived_polygon(geometry, image):
    """Remove only zero-length consecutive/closing edges, without editing evidence."""
    points = tuple((_border_coordinate(x, image["width"]), _border_coordinate(y, image["height"]))
                   for x, y in geometry_policy._ring_coordinates(geometry))
    normalized = []
    for point in points:
        if not normalized or normalized[-1] != point:
            normalized.append(point)
    if len(normalized) > 1 and normalized[0] == normalized[-1]:
        normalized.pop()
    return tuple(normalized)


def _derived_geometry(item, kind, image):
    if kind == "polygon_ring":
        return _derived_polygon(item["geometry"], image)
    geometry_policy._container(item["geometry"], length=4)
    return tuple(_border_coordinate(value, image["height" if index % 2 else "width"])
                 for index, value in enumerate(item["geometry"]))


def serialize_labels(plan, annotation, mapping):
    """Preserve validated task geometry, resolving redundant COCO exports."""
    image, semantics = annotation["image"], annotation["semantics"]
    if (image["encoded_format"] not in ("PNG", "JPEG") or image["exif_orientation"] not in range(1, 9)
            or annotation["coordinate_frame"] != "exif_transposed_pixels"):
        _geometry_failure("Expected JPEG or PNG with annotations in the EXIF-corrected pixel frame.")
    if set(semantics) - {"boxes", "polygons", "coco_instance_groups"}:
        _geometry_failure("The annotation contains geometry representations unsupported by this converter.")
    grouped = _singleton_groups(semantics)
    segment = plan.model_identity.architecture_head == "instance_segment"
    boxes, polygons = semantics["boxes"], semantics["polygons"]
    if grouped and boxes and polygons:
        _paired_representations(boxes, polygons, image)
        if segment:
            boxes = ()
        else:
            polygons = ()
    elif not segment and boxes and polygons and all(
            item["instance_id"] > 0 for item in (*boxes, *polygons)):
        # Stable sidecar IDs are stronger evidence than parser row order.
        # Apply the same complete, unique envelope pairing as singleton COCO
        # objects, but never infer identity for an unpaired or zero-ID row.
        _paired_representations(boxes, polygons, image)
        # The approved box is the detection target. The pairing validator
        # proves label, identity, finite in-frame polygon envelope and box
        # parity. Polygon interior topology is irrelevant to this box-only
        # task; segmentation and polygon-only detection still validate it.
        polygons = ()
    elif segment:
        # Preserve the original contract for explicit sidecar identities,
        # including images where only a subset of polygons has paired boxes.
        by_id = {item["instance_id"]: item for item in polygons}
        paired = set()
        for box in boxes:
            identity = box["instance_id"]
            polygon = by_id.get(identity)
            if not identity or identity in paired or polygon is None or box["label"] != polygon["label"]:
                _geometry_failure("A redundant segmentation box cannot be paired with a unique polygon of the same instance ID and label.")
            points = polygon["geometry"]
            if (not points or any(len(point) != 2 for point in points)
                    or box["geometry"] != [min(p[0] for p in points), min(p[1] for p in points),
                                          max(p[0] for p in points), max(p[1] for p in points)]):
                _geometry_failure("A redundant segmentation box does not match its polygon envelope.")
            paired.add(identity)
        boxes = ()
    items = tuple((item, "box_xyxy") for item in boxes) + tuple(
        (item, "polygon_ring") for item in polygons)
    try:
        converted = geometry_policy.convert_training_geometry_collection(
            plan.geometry_policy, source_geometries=tuple(
                (kind, _derived_geometry(item, kind, image)) for item, kind in items),
            coordinate_frame=annotation["coordinate_frame"], image_width=image["width"], image_height=image["height"])
    except geometry_policy.TrainingGeometryPolicyError as error:
        error.preparation_geometry_detail = getattr(error, "detail", None)
        index = getattr(error, "geometry_index", None)
        if index is not None:
            item, kind = items[index]
            error.detail = (f"{kind.replace('_', ' ')} instance {item['instance_id']} ({item['label']}): "
                            f"{getattr(error, 'detail', str(error))}")
        raise
    lines, seen = [], set()
    for (item, _), (_, coordinates, _) in zip(items, converted):
        class_id = mapping[item["label"]]
        if type(class_id) is not int or not 0 <= class_id < len(mapping):
            publication._fail("invalid_class_mapping")
        # Grouped legacy rows have explicit object boundaries but no
        # sidecar IDs. Positive IDs retain the original uniqueness check.
        if item["instance_id"] or not grouped:
            if item["instance_id"] in seen:
                _geometry_failure("The converted annotation contains duplicate instance IDs.", "duplicate_instance")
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


def _normalized_png(raw, metadata):
    from io import BytesIO
    from PIL import Image, ImageOps
    from .pixel_evaluation import MAX_IMAGE_PIXELS

    with Image.open(BytesIO(raw)) as image:
        if (image.width * image.height > MAX_IMAGE_PIXELS or image.mode not in ("RGB", "L")
                or image.format != metadata["encoded_format"] or getattr(image, "n_frames", 1) != 1
                or image.getexif().get(274, 1) != metadata["exif_orientation"]):
            _geometry_failure("Use a single RGB or grayscale image up to 4,194,304 pixels for conversion.")
        corrected = ImageOps.exif_transpose(image)
        if corrected.size != (metadata["width"], metadata["height"]):
            _geometry_failure("Decoded image dimensions do not match approved coordinates.")
        corrected.info.clear()
        output = BytesIO()
        corrected.save(output, format="PNG", optimize=False, compress_level=6)
        return output.getvalue()


def _read_normalized(capture, path, metadata):
    return _normalized_png(capture(path), metadata)


def _member_assets(plan, snapshot, members, mapping, capture, descriptors, *, provenance, excluded=(), stage_progress=None):
    if stage_progress is not None:
        stage_progress("convert", 0, len(members))
    for index, member in enumerate(members, 1):
        try:
            image_bytes = capture(member.image_path)
            annotation = snapshots.decode_json(capture(member.annotation_path))
            snapshots.validate_annotation(annotation, snapshot.spec, member, image_bytes)
            descriptor = descriptors[member.image_path]
            if descriptor.sha256 in excluded:
                publication._fail("evaluation_dataset_overlap")
            labels = serialize_labels(plan, annotation, mapping)
            meta = annotation["image"]
            if meta["encoded_format"] == "PNG" and meta["exif_orientation"] == 1:
                asset = publication.AssetSource(descriptor.byte_size, descriptor.sha256, partial(capture, member.image_path))
            else:
                derived = _normalized_png(image_bytes, meta)
                digest = publication.digest(derived)
                if digest in excluded:
                    publication._fail("evaluation_dataset_overlap")
                transforms = provenance.setdefault("normalization", {"schema_version": 1, "members": {}})
                transforms["members"][member.stable_image_id] = {
                    "raw": descriptor.sha256, "derived": digest, "orientation": meta["exif_orientation"],
                    "width": meta["width"], "height": meta["height"], "format": meta["encoded_format"]}
                asset = publication.AssetSource(len(derived), digest, partial(_read_normalized, capture, member.image_path, meta))
                del derived
            yield member.stable_image_id + ".png", asset
            yield member.stable_image_id + ".txt", labels
        except (publication.PublicationError, geometry_policy.TrainingGeometryPolicyError,
                snapshots.MaterializationError) as error:
            if isinstance(error, geometry_policy.TrainingGeometryPolicyError) and not hasattr(error, "preparation_geometry_detail"):
                error.preparation_geometry_detail = getattr(error, "detail", None)
            preparation_diagnostics.member_failure(error, member, index, len(members))
            raise
        if stage_progress is not None:
            stage_progress("convert", index, len(members))


def _dataset_binding(wire, selection=None):
    """Only inputs which affect the generated image/label/split bytes."""
    split = wire["split_plan"]
    return {**{key: wire[key] for key in ("task_identity", "adapter_identity", "geometry_policy")},
            "class_map_digest": split["class_map_digest"],
            "population": selection if selection is not None else {
                "snapshot_id": wire["snapshot_id"], "spec_digest": split["spec_digest"],
                "train_member_ids": split["train_member_ids"],
                "validation_member_ids": split["validation_member_ids"]}}


def _shared_provenance(provenance):
    selection = provenance.get("selection")
    return {"preparation_contract": "ultralytics-shared-png-vectors-v2",
            **({"normalization": provenance["normalization"]} if "normalization" in provenance else {}),
            "dataset_binding": _dataset_binding(provenance["plan"], selection),
            "class_order": provenance["class_order"]}


def matches_preparation(provenance, wire, *, local=False, selection=None):
    """Accept legacy exact plans, or compatible local dataset commitments.

    The execution request always retains its own full immutable training plan.
    Held-out source identity and leakage are checked independently for every
    evaluation, even when the prepared population is reused.
    """
    if type(provenance) is not dict:
        return False
    if local:
        from core.trainer.class_map_identity import class_map_digest
        try:
            classes = provenance["class_order"]
            if ([item["class_id"] for item in classes] != list(range(len(classes)))
                    or class_map_digest([item["label"] for item in classes]) != wire["split_plan"]["class_map_digest"]):
                return False
        except (ValueError, KeyError, TypeError):
            return False
    if "normalization" in provenance:
        transforms = provenance["normalization"]
        split = wire["split_plan"]
        members = set(selection["member_ids"] if selection else split["train_member_ids"] + split["validation_member_ids"])
        if (type(transforms) is not dict or set(transforms) != {"schema_version", "members"}
                or type(transforms["schema_version"]) is not int or transforms["schema_version"] != 1
                or type(transforms["members"]) is not dict or not transforms["members"]
                or not members.issuperset(transforms["members"])):
            return False
        for row in transforms["members"].values():
            if (type(row) is not dict or set(row) != {"raw", "derived", "orientation", "width", "height", "format"}
                    or any(type(row[key]) is not str or not publication._SHA.fullmatch(row[key]) for key in ("raw", "derived"))
                    or any(type(row[key]) is not int or row[key] < 1 for key in ("width", "height", "orientation"))
                    or row["orientation"] > 8 or row["format"] not in ("PNG", "JPEG")
                    or row["width"] * row["height"] > 4 * 1024 * 1024):
                return False
        provenance = {key: value for key, value in provenance.items() if key != "normalization"}
    contract = provenance.get("preparation_contract")
    if contract == "ultralytics-shared-png-vectors-v2":
        if not local or set(provenance) != {"preparation_contract", "dataset_binding", "class_order"}:
            return False
        return provenance["dataset_binding"] == _dataset_binding(wire, selection)
    expected = "ultralytics-independent-png-vectors-v1" if selection is not None else "ultralytics-png-vectors-v1"
    if contract != expected or provenance.get("selection") != selection:
        return False
    if provenance.get("plan") == wire:
        return True
    if not local:
        return False
    from core.trainer.training_plan import training_plan_from_dict
    try:
        producer = training_plan_from_dict(provenance["plan"]).to_dict()
        return _dataset_binding(producer, selection) == _dataset_binding(wire, selection)
    except (ValueError, KeyError, TypeError):
        return False


def _local_publication(destination, scope, provenance, assets, *, reuse, include_assets,
                       progress, submission_id, recorded_id, stage_progress=None):
    """Reuse complete, exact bytes; never relabel an existing publication.

    Older local publications retain their producer plan/manifest/identity.
    New ones have a canonical dataset-only identity. Interrupted reservations
    remain tied to their recorded publication ID.
    """
    shared = _shared_provenance(provenance)
    facts = {name: publication.asset_fact(asset) for name, asset in assets}
    files = [{"name": name, "size": size, "sha256": sha}
             for name, (size, sha) in sorted(facts.items())]
    original = publication.digest(publication.canonical({
        "scope_id": scope, "provenance": shared, "files": files}))
    legacy_id = publication.digest(publication.canonical({
        "scope_id": scope, "provenance": provenance,
        "files": [[name, sha] for name, (_, sha) in sorted(facts.items())]}))
    selection = provenance.get("selection")

    def verify(identifier):
        if stage_progress is not None:
            stage_progress("reuse")
        found = publication.read_publication(destination, identifier, expected_assets=assets,
                                            include_assets=include_assets)
        if found is None:
            publication._fail("publication_conflict")
        meta = json.loads(found.manifest)["provenance"]
        if (meta.get("normalization") != provenance.get("normalization") or meta["class_order"] != provenance["class_order"] or
                not matches_preparation(meta, provenance["plan"], local=True, selection=selection)):
            publication._fail("plan_binding_mismatch")
        if progress is not None:
            progress(identifier, 0, len(assets))
            progress(identifier, len(assets), len(assets), ready=True)
        return found

    # Generations retain the exact reclaimed commitment; a tombstone is
    # never overwritten or silently turned back into a live publication.
    identifier = original
    for _ in range(publication.MAX_RECLAIMED + 1):
        if not publication._matches_reclaimed(destination, scope, identifier, shared, assets):
            break
        identifier = publication.digest(publication.canonical(
            ["trainer-shared-dataset-generation-v1", original, identifier]))
    else:
        publication._fail("publication_capacity")

    chosen = shared
    # Inspect only committed publication metadata to select candidates;
    # every selected asset is then freshly verified through pinned handles.
    candidates = []
    try:
        with publication._namespace(destination) as parent:
            from core.storage import ownership
            with ownership.initialization_lock(parent.path, passive=True):
                names = publication._entries(parent) - {".storage.lock"}
                if len(names) > publication.MAX_LOCAL_RESERVATIONS + publication.MAX_RECLAIMED:
                    publication._fail("budget_unknown")
                for name in sorted(names):
                    publication._id(name)
                    if recorded_id is not None and name != recorded_id:
                        continue
                    with parent.child(name) as directory:
                        present = publication._entries(directory)
                        if "owner.json" not in present or present & {
                                publication.RECLAMATION, publication.RECLAIMED, publication.RECLAMATION_PENDING}:
                            continue
                        raw = publication.read_file(directory, "manifest.json", limit=publication.MAX_METADATA_BYTES)
                        meta = json.loads(raw)
                        if (publication.canonical(meta) != raw or meta.get("scope_id") != scope
                                or meta.get("publication_id") != name):
                            publication._fail("publication_corrupt")
                        if (meta["files"] == files and meta["provenance"].get("normalization") == shared.get("normalization")
                                and meta["provenance"].get("class_order") == shared["class_order"]
                                and matches_preparation(meta["provenance"], provenance["plan"],
                                                        local=True, selection=selection)):
                            _, reservation = publication._record(directory, name, scope)
                            if reservation["charge"] == publication.LOCAL_DATA_BYTES:
                                candidates.append(name)
    except FileNotFoundError:
        pass
    if candidates and reuse:
        return verify(identifier if identifier in candidates else candidates[0])
    if recorded_id is not None and submission_id is None:
        publication._fail("publication_changed")
    if recorded_id is not None and recorded_id != identifier:
        # Resume an older plan-bound reservation, including its previously
        # recorded successor. Never change a durable preparation identity.
        if submission_id is None:
            publication._fail("publication_changed")
        legacy = publication.publication_for_submission(destination, legacy_id,
            submission_id=submission_id, recorded_id=recorded_id,
            provenance=provenance, assets=assets)
        if legacy != recorded_id:
            publication._fail("publication_changed")
        identifier, chosen = legacy, provenance
    notify = _publication_progress(progress, identifier, stage_progress)
    if notify is not None:
        notify(0, len(assets))
    try:
        result = publication.publish(destination, identifier, provenance=chosen, assets=assets,
            research="local", include_assets=include_assets, progress=notify,
            resumable=True, resume=reuse)
    except publication.PublicationError as error:
        if not reuse or error.code != "publication_conflict":
            raise
        return verify(identifier)
    if json.loads(result.manifest)["provenance"] != chosen:
        publication._fail("publication_changed")
    if progress is not None:
        progress(identifier, len(assets), len(assets), ready=True)
    return result


def _publication_progress(progress, identifier, stage_progress):
    if progress is None and stage_progress is None:
        return None
    def notify(completed, total):
        if progress is not None:
            progress(identifier, completed, total)
        if stage_progress is not None:
            stage_progress("publish", completed, total)
            if completed == total:
                stage_progress("verify")
    return notify


def _publish_dataset(destination, scope, provenance, assets, *, research, reuse, include_assets,
                     progress=None, resume=False, submission_id=None, recorded_id=None, stage_progress=None,
                     local_accounting=False):
    assets = tuple(sorted(assets))
    if research == "local":
        return _local_publication(destination, scope, provenance, assets, reuse=reuse,
                                  include_assets=include_assets, progress=progress,
                                  submission_id=submission_id, recorded_id=recorded_id, stage_progress=stage_progress)
    publication_id = publication.digest(publication.canonical({
        "scope_id": scope, "provenance": provenance,
        "files": [[name, publication.asset_fact(asset)[1]] for name, asset in assets]}))
    if submission_id is not None or recorded_id is not None:
        if submission_id is None or progress is None:
            publication._fail("invalid_assets")
        publication_id = publication.publication_for_submission(
            destination, publication_id, submission_id=submission_id, recorded_id=recorded_id,
            provenance=provenance, assets=assets)
    notify = _publication_progress(progress, publication_id, stage_progress)
    if notify is not None:
        notify(0, len(assets))
    try:
        committed = publication.publish(destination, publication_id, provenance=provenance, assets=assets,
                                        research=research, include_assets=include_assets, progress=notify,
                                        resumable=progress is not None, resume=resume,
                                        local_accounting=local_accounting)
    except publication.PublicationError as error:
        if not reuse or error.code != "publication_conflict":
            raise
        if stage_progress is not None:
            stage_progress("reuse")
        committed = publication.read_publication(destination, publication_id, expected_assets=assets,
                                                 include_assets=include_assets)
    if committed is None or json.loads(committed.manifest)["provenance"] != provenance:
        publication._fail("publication_conflict")
    if progress is not None:
        progress(publication_id, len(assets), len(assets), ready=True)
    return committed


def _prepare_dataset(plan, *, destination, head, reuse, research, include_assets, progress, resume,
                     submission_id, recorded_id, stage_progress=None):
    """Validate a member at a time before reserving the immutable publication."""
    project = publication.validate_destination(destination)
    fresh, snapshot = builder._revalidate_with_snapshot(plan, root=destination._root)
    wire = fresh.to_dict()
    from core.trainer.composition_snapshot import read_receipt

    if receipt := read_receipt(snapshot):
        from core.trainer.adaptation import CompositionEligibilityError, assert_composition_current

        try:
            assert_composition_current(project, receipt)
        except CompositionEligibilityError as exc:
            error = publication.PublicationError("composition_eligibility_changed")
            error.preparation_geometry_detail = str(exc)
            raise preparation_diagnostics.composition_input_failure(error, exc) from exc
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
    reader = _capture(destination, snapshot, research=research)
    with reader as (capture, descriptors):
        assets.extend(_member_assets(fresh, snapshot, snapshot.manifest.members, mapping, capture, descriptors,
                                    provenance=provenance, stage_progress=stage_progress))
        return _publish_dataset(destination, project.scope_id, provenance, assets, research=research,
                                reuse=reuse, include_assets=include_assets, progress=progress, resume=resume,
                                submission_id=submission_id, recorded_id=recorded_id, stage_progress=stage_progress)


def _verify_independent_selection(project, plan, snapshot):
    from core.trainer.adaptation import assert_independent_test
    from core.trainer.image_identity import IndependenceUnverified, SuspectedCopy, TestOverlap
    from core.storage import StorageError

    try:
        assert_independent_test(project, plan, snapshot)
    except (ValueError, OSError, KeyError, StorageError) as exc:
        if isinstance(exc, TestOverlap):
            code = "evaluation_dataset_overlap"
        elif isinstance(exc, SuspectedCopy):
            code = "evaluation_image_match_suspected"
        else:
            code = "evaluation_independence_unverified"
        detail = (str(exc) if isinstance(exc, (TestOverlap, IndependenceUnverified))
                  else "Known training lineage could not be verified.")
        error = publication.PublicationError(code)
        error.preparation_geometry_detail = detail
        raise preparation_diagnostics.with_failure(error, "independent_test", detail=detail) from exc


@publication._errors
def inspect_evaluation_geometry(plan, *, project, snapshot_id):
    """Read-only advisory check of the exact sealed inputs and task converter.

    Actual evaluation admission still verifies source output/checkpoint
    custody, publication bytes, population, overlap and executor constraints.
    """
    destination = project.provider_dataset_destination()
    snapshot = snapshots.load_materialized_snapshot(destination._root, snapshot_id)
    if snapshot.spec.class_map_digest != plan.split_plan.to_dict()["class_map_digest"]:
        publication._fail("invalid_class_mapping")
    members = snapshot.manifest.members
    if not 1 <= len(members) <= 95:
        publication._fail("publication_too_large")
    source_ids = set(plan.split_plan.to_dict()["train_member_ids"]) | set(plan.split_plan.to_dict()["validation_member_ids"])
    mapping = {item.label: item.class_id for item in snapshot.spec.class_map}
    issues = []
    try:
        _verify_independent_selection(project, plan, snapshot)
    except publication.PublicationError as error:
        issues.append({"image": None, "code": error.code, "detail": error.preparation_geometry_detail})
    with _capture(destination, snapshot, research="local") as (capture, _):
        for member in members:
            image = capture(member.image_path)
            annotation = snapshots.decode_json(capture(member.annotation_path))
            snapshots.validate_annotation(annotation, snapshot.spec, member, image)
            if member.stable_image_id in source_ids:
                issues.append({"image": member.normalized_source_path, "code": "evaluation_dataset_overlap"})
                continue
            try:
                serialize_labels(plan, annotation, mapping)
                meta = annotation["image"]
                if meta["encoded_format"] != "PNG" or meta["exif_orientation"] != 1:
                    _normalized_png(image, meta)
            except (publication.PublicationError, geometry_policy.TrainingGeometryPolicyError) as error:
                issue = {"image": member.normalized_source_path, "code": error.code}
                if detail := getattr(error, "detail", None):
                    issue["detail"] = detail[:512]
                issues.append(issue)
    return {"project_scope": project.scope_id, "snapshot_id": snapshot_id,
            "images": len(members), "issues": issues}


@publication._errors
def prepare_independent_dataset(plan, *, project, snapshot_id, source_dataset, research=False, expected_id=None,
                                local_accounting=False):
    """Seal an approved evaluation-only snapshot under the same project authority."""
    destination = project.provider_dataset_destination()
    snapshot = snapshots.load_materialized_snapshot(destination._root, snapshot_id)
    _verify_independent_selection(project, plan, snapshot)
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
    if held_out & source_ids:
        publication._fail("evaluation_dataset_overlap")
    if not source_images:
        publication._fail("evaluation_independence_unverified")
    source_images.update(row["raw"] for row in source["provenance"].get("normalization", {}).get("members", {}).values())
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
        assets.extend(_member_assets(plan, snapshot, members, mapping, capture, descriptors, provenance=provenance, excluded=source_images))
        dataset = _publish_dataset(destination, project.scope_id, provenance, assets, research=research,
                                   reuse=True, include_assets=False,
                                   recorded_id=expected_id if research == "local" else None,
                                   local_accounting=local_accounting)
        if expected_id is not None and dataset.publication_id != expected_id:
            publication._fail("publication_changed")
    return dataset, selection

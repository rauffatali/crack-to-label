"""Sealed Trainer snapshots derived from independently verified publications."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import tempfile

from core.storage import ownership

from . import materialization as engine
from . import materialized_snapshot as sealed
from . import snapshot_spec as specs
from .dataset_composition import CompositionError
from .output_identity import annotation_semantic_digest, class_map_digest, raw_identity_digest
from .paths import ensure_directory, inspect_path, snapshot_base, snapshot_publication_lock
from .readiness import content_record_key

RECEIPT = "composition.json"
MAX_RECEIPT_BYTES = 16 << 20


def validate_receipt(value, manifest):
    members = {member.stable_image_id: member for member in manifest.members}
    descriptors = {item.relative_path: item for item in manifest.files}
    if (value["schema_version"] != 1 or value["kind"] not in ("adaptation", "independent_test")
            or value["task"] not in ("detect", "segment") or set(value["members"]) != set(members)):
        raise CompositionError("Invalid composed snapshot receipt.")
    roles = ("train", "validation") if value["kind"] == "adaptation" else ("test",)
    for identifier, row in value["members"].items():
        member = members[identifier]
        if (row["role"] not in roles or not row["origins"]
                or row["image_sha256"] != descriptors[member.image_path].sha256
                or row["annotation_sha256"] != member.annotation_semantic_digest):
            raise CompositionError("Invalid composed member evidence.")


def read_receipt(snapshot):
    descriptor = next((item for item in snapshot.manifest.files if item.relative_path == RECEIPT), None)
    if descriptor is None:
        return None
    if descriptor.byte_size > MAX_RECEIPT_BYTES:
        raise CompositionError("The composition receipt exceeds the supported size.")
    encoded = sealed._read_file(snapshot.path / RECEIPT)
    sealed._verify_file_bytes(encoded, descriptor)
    value = sealed.decode_json(encoded)
    if sealed.canonical_json(value) != encoded:
        raise CompositionError("The composition receipt must use canonical encoding.")
    validate_receipt(value, snapshot.manifest)
    return value


def matches_training_binding(receipt, plan):
    """A fresh run pins the parent; exact continuation keeps the same dataset."""
    from .training_continuation import continuation_of

    expected_task = {"detect": "object_detection", "segment": "instance_segmentation"}[receipt["task"]]
    if receipt["kind"] != "adaptation" or plan["task_identity"]["task_kind"] != expected_task:
        return False
    if plan.get("initialization") == receipt["parent"]:
        return True
    continuation = continuation_of(plan)
    return bool(continuation and "dataset_expansion" not in continuation
                and continuation["project_scope"] == receipt["parent"]["project_scope"]
                and continuation["snapshot_id"] == plan["snapshot_id"])


def map_annotation(annotation, labels, task):
    semantics = annotation["semantics"]
    geometry = "boxes" if task == "detect" else "polygons"
    if any(semantics.values()) and not semantics[geometry]:
        raise CompositionError("Approved geometry is incompatible with the parent task.")
    indices = {label: i for i, label in enumerate(labels)}
    try:
        references = {kind: [indices[shape["label"]] for shape in shapes]
                      for kind, shapes in semantics.items()}
    except KeyError as exc:
        raise CompositionError("An annotation class is absent from the parent checkpoint.") from exc
    return {**annotation, "class_ids": references}


def _publication_contents(metadata, labels, population, inputs):
    labels_digest = class_map_digest(labels)
    classes = tuple(specs.SnapshotClass(i, label) for i, label in enumerate(labels))
    members, selected, files, receipt_rows, payloads = [], [], [], {}, []
    source_files = {}
    for image_sha, origins in sorted(population.items()):
        source = origins[0]
        snapshot, original, annotation, _ = inputs[source]
        if source.snapshot_id not in source_files:
            source_files[source.snapshot_id] = {item.relative_path: item for item in snapshot.manifest.files}
        descriptor = source_files[source.snapshot_id][original.image_path]
        if descriptor.sha256 != image_sha:
            raise CompositionError("Composed image evidence is inconsistent.")
        folder = "test" if source.role == "test" else "images"
        relative = f"{folder}/{image_sha}.png"
        identifier = content_record_key(relative)
        annotation = {**map_annotation(annotation, labels, metadata["task"]), "stable_image_id": identifier}
        semantic_digest = annotation_semantic_digest(annotation["semantics"])
        raw = raw_identity_digest(
            normalized_rel_path=relative, image_sha256=image_sha, annotation_digest=semantic_digest,
            class_map_digest=labels_digest, source_layout="canonical",
            schema_version=specs.RAW_IDENTITY_SCHEMA_VERSION,
        )
        prefix = f"m/{identifier}"
        image_path, annotation_path = f"{prefix}/image.bin", f"{prefix}/annotation.json"
        encoded = sealed.canonical_json(annotation)
        files.extend((replace(descriptor, relative_path=image_path),
                      sealed.MaterializedFileDescriptor(annotation_path, len(encoded), sealed.sha256(encoded))))
        payloads.append((snapshot.path / descriptor.relative_path, descriptor, image_path, annotation_path, annotation))
        members.append(sealed.MaterializedSnapshotMember(
            identifier, relative, raw, "canonical", original.approval_state, original.annotation_count,
            semantic_digest, image_path, annotation_path,
        ))
        selected.append(specs.SnapshotMember(
            identifier, relative, raw, raw, raw, "approved", original.approval_state,
            original.annotation_count, labels_digest,
        ))
        receipt_rows[identifier] = {
            "role": source.role, "image_sha256": image_sha, "annotation_sha256": semantic_digest,
            "origins": [{**asdict(origin), **inputs[origin][3]} for origin in origins],
        }
    summary = specs._summary_for(selected, classes)
    spec_fields = dict(schema_version=specs.SNAPSHOT_SPEC_SCHEMA_VERSION,
                       raw_identity_schema_version=specs.RAW_IDENTITY_SCHEMA_VERSION,
                       class_map=classes, members=tuple(selected), summary=summary)
    digest = specs._semantic_digest(**spec_fields, class_map_digest_value=labels_digest)
    spec = specs.SnapshotSpec(**spec_fields, spec_id=digest, spec_digest=digest,
                              class_map_digest=labels_digest, created_at=metadata["created_at"])
    specs.validate_snapshot_spec(spec)
    receipt = sealed.canonical_json({**metadata, "members": receipt_rows})
    if len(receipt) > MAX_RECEIPT_BYTES:
        raise CompositionError("The composition receipt exceeds the supported size.")
    documents = (("spec.json", sealed.canonical_json(spec.to_dict())), (RECEIPT, receipt))
    files.extend(sealed.MaterializedFileDescriptor(path, len(data), sealed.sha256(data)) for path, data in documents)
    return sealed.build_manifest(spec, members, files), documents, payloads


def publish(root, *, metadata, labels, population, inputs, recheck):
    """Reuse a verified identity or seal a private stage before atomic publication."""
    manifest, documents, payloads = _publication_contents(metadata, labels, population, inputs)
    base = snapshot_base(root)
    final = base / manifest.snapshot_id
    if inspect_path(final) is not None:
        with engine._root_lock(root), snapshot_publication_lock(root), recheck():
            if inspect_path(final) is not None:
                return replace(sealed.verify_snapshot_directory(final, manifest.snapshot_id), reused=True)

    with engine._root_lock(root), snapshot_publication_lock(root):
        ensure_directory(base / ".staging")
        stage = Path(tempfile.mkdtemp(prefix="compose-", dir=base / ".staging"))
        owner_info = inspect_path(stage)
        owner = (owner_info.st_dev, owner_info.st_ino)
    try:
        def write_member(payload):
            source_path, descriptor, image_path, annotation_path, annotation = payload
            image = sealed._read_file(source_path)
            sealed._verify_file_bytes(image, descriptor)
            engine._write_file(stage / image_path, image)
            engine._write_file(stage / annotation_path, sealed.canonical_json(annotation))

        ensure_directory(stage / "m")
        if len(payloads) >= 8:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for _ in pool.map(write_member, payloads):
                    pass
        else:
            for payload in payloads:
                write_member(payload)
        for path, data in documents:
            engine._write_file(stage / path, data)
        engine._write_file(stage / "manifest.json", sealed.canonical_json(manifest.to_dict()))
        engine._verify_produced(stage, manifest.snapshot_id)
        with engine._root_lock(root), snapshot_publication_lock(root), recheck():
            if inspect_path(final) is not None:
                return replace(sealed.verify_snapshot_directory(final, manifest.snapshot_id), reused=True)
            engine._publish_stage(stage, final, owner)
            stage = None
            ownership.sync_directory(base)
        return engine._verify_produced(final, manifest.snapshot_id)
    finally:
        if stage is not None and not engine._cleanup_stage(stage, owner):
            raise CompositionError("Composition staging could not be removed safely.")

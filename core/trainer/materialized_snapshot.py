"""Canonical, deeply verified snapshots of the approved app interpretation.

Polygon evidence preserves current app semantics, not lossless raster topology.
Unkeyed digests provide identity and integrity, not authentication.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import stat
from threading import Lock

from PIL import Image, ImageOps

from .output_identity import (
    CapturedAppOutput, _canonical_ring, annotation_semantic_digest, raw_identity_digest,
)
from .paths import TrainerPathError, inspect_path, snapshot_base, validate_training_root
from .snapshot_spec import (
    SnapshotSpec, SnapshotSpecError, SnapshotSummary, snapshot_spec_from_json, validate_snapshot_spec,
)


MATERIALIZATION_SCHEMA_VERSION = 1
ANNOTATION_SCHEMA_VERSION = 1
MATERIALIZATION_DOMAIN = "trainer_materialized_snapshot_v1"
_METADATA_CACHE_LIMIT = 8192
_METADATA_CACHE = OrderedDict()
_METADATA_LOCK = Lock()
_HASH_WORKERS = 4
_HASH_POOL = ThreadPoolExecutor(max_workers=_HASH_WORKERS, thread_name_prefix="trainer-snapshot-hash")
_MAX_PARALLEL_PAYLOAD_BYTES = 256 << 10
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
SNAPSHOT_RECLAMATION_MARKERS = ("snapshot-reclamation.json", "snapshot-reclaimed.json",
                                ".snapshot-reclamation.pending")


class MaterializationError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _corrupt(message="The materialized snapshot is inconsistent."):
    raise MaterializationError("snapshot_corrupt", message)


def canonical_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _fields(value, required, optional=()):
    if type(value) is not dict or not set(required) <= value.keys() or value.keys() - set(required) - set(optional):
        _corrupt("Unexpected or missing snapshot fields.")
    return value


def decode_json(encoded: bytes):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                _corrupt("Duplicate persisted JSON key.")
            value[key] = item
        return value

    def nonfinite(_):
        _corrupt("Non-finite JSON numbers are unsupported.")

    try:
        value = json.loads(encoded.decode("utf-8"), object_pairs_hook=pairs, parse_constant=nonfinite)
        if canonical_json(value) != encoded:
            _corrupt("Persisted JSON must use canonical encoding.")
        return value
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, MaterializationError):
            raise
        raise MaterializationError("snapshot_corrupt", "Persisted JSON is invalid.") from exc


@dataclass(frozen=True)
class MaterializedFileDescriptor:
    relative_path: str
    byte_size: int
    sha256: str


@dataclass(frozen=True)
class MaterializedSnapshotMember:
    stable_image_id: str
    normalized_source_path: str
    expected_raw_identity: str
    source_layout: str
    approval_state: str
    annotation_count: int
    annotation_semantic_digest: str
    image_path: str
    annotation_path: str


MaterializedSnapshotSummary = SnapshotSummary


@dataclass(frozen=True)
class MaterializedSnapshotManifest:
    domain: str
    schema_version: int
    representation_version: int
    snapshot_id: str
    snapshot_digest: str
    spec_digest: str
    class_map_digest: str
    summary: MaterializedSnapshotSummary
    payload_file_count: int
    payload_byte_count: int
    files: tuple[MaterializedFileDescriptor, ...]
    members: tuple[MaterializedSnapshotMember, ...]

    def to_dict(self):
        value = asdict(self)
        value["files"] = [asdict(item) for item in self.files]
        value["members"] = [asdict(item) for item in self.members]
        return value


@dataclass(frozen=True)
class MaterializedSnapshot:
    path: Path
    manifest: MaterializedSnapshotManifest
    spec: SnapshotSpec
    reused: bool = False

    def response(self):
        return {
            "snapshot_id": self.manifest.snapshot_id,
            "snapshot_digest": self.manifest.snapshot_digest,
            "spec_digest": self.spec.spec_digest,
            "summary": self.spec.summary.to_dict(),
            "materialized": True, "verified": True, "reused": self.reused,
        }


def manifest_digest(value: dict) -> str:
    # spec.json's descriptor binds descriptive metadata excluded by spec_digest.
    return sha256(canonical_json({key: item for key, item in value.items()
                                  if key not in {"snapshot_id", "snapshot_digest"}}))


def build_manifest(spec, members, files) -> MaterializedSnapshotManifest:
    files = tuple(sorted(files, key=lambda item: item.relative_path))
    manifest = MaterializedSnapshotManifest(
        MATERIALIZATION_DOMAIN, MATERIALIZATION_SCHEMA_VERSION, ANNOTATION_SCHEMA_VERSION,
        "", "", spec.spec_digest, spec.class_map_digest, spec.summary,
        len(files), sum(item.byte_size for item in files), files, tuple(members),
    )
    data = manifest.to_dict()
    data["snapshot_id"] = data["snapshot_digest"] = manifest_digest(data)
    return manifest_from_dict(data)


def manifest_from_dict(value) -> MaterializedSnapshotManifest:
    data = _fields(value, tuple(MaterializedSnapshotManifest.__dataclass_fields__))
    if (type(data["schema_version"]) is not int or data["schema_version"] != 1
            or type(data["representation_version"]) is not int or data["representation_version"] != 1):
        raise MaterializationError("unsupported_materialization_schema", "The materialization schema is unsupported.")
    if data["domain"] != MATERIALIZATION_DOMAIN:
        _corrupt("Unknown materialization domain.")
    for name in ("snapshot_id", "snapshot_digest", "spec_digest", "class_map_digest"):
        if type(data[name]) is not str or not _DIGEST.fullmatch(data[name]):
            _corrupt("Invalid manifest digest.")
    for name in ("payload_file_count", "payload_byte_count"):
        if type(data[name]) is not int or data[name] < 0:
            _corrupt("Invalid payload aggregate.")
    summary = _fields(data["summary"], tuple(SnapshotSummary.__dataclass_fields__))
    if any(type(item) is not int or item < 0 for item in summary.values()):
        _corrupt("Invalid summary.")
    if type(data["files"]) is not list or type(data["members"]) is not list:
        _corrupt("Manifest descriptors must be arrays.")
    files = []
    for item in data["files"]:
        item = _fields(item, tuple(MaterializedFileDescriptor.__dataclass_fields__))
        if (type(item["relative_path"]) is not str or type(item["byte_size"]) is not int
                or item["byte_size"] < 0 or type(item["sha256"]) is not str or not _DIGEST.fullmatch(item["sha256"])):
            _corrupt("Invalid file descriptor.")
        files.append(MaterializedFileDescriptor(**item))
    paths = [item.relative_path for item in files]
    if paths != sorted(set(paths)):
        _corrupt("Duplicate or unordered file descriptors.")
    members = []
    for item in data["members"]:
        item = _fields(item, tuple(MaterializedSnapshotMember.__dataclass_fields__))
        if (any(type(item[name]) is not str for name in item if name != "annotation_count")
                or type(item["annotation_count"]) is not int or item["annotation_count"] < 0
                or item["source_layout"] not in {"canonical", "legacy"}
                or not _DIGEST.fullmatch(item["annotation_semantic_digest"])):
            _corrupt("Invalid member descriptor.")
        members.append(MaterializedSnapshotMember(**item))
    if data["snapshot_id"] != data["snapshot_digest"] or data["snapshot_digest"] != manifest_digest(data):
        _corrupt("Snapshot digest mismatch.")
    return MaterializedSnapshotManifest(
        **{key: data[key] for key in data if key not in {"files", "members", "summary"}},
        summary=SnapshotSummary(**summary), files=tuple(files), members=tuple(members),
    )


def canonical_annotation(spec, member, evidence: CapturedAppOutput) -> dict:
    labels = {item.label: item.class_id for item in spec.class_map}
    semantics = evidence.semantics
    return {
        "schema_version": ANNOTATION_SCHEMA_VERSION,
        "stable_image_id": member.stable_image_id,
        "coordinate_frame": "exif_transposed_pixels",
        "image": {
            "encoded_format": evidence.encoded_format,
            "raw_width": evidence.raw_size[0], "raw_height": evidence.raw_size[1],
            "width": evidence.size[0], "height": evidence.size[1],
            "exif_orientation": evidence.exif_orientation,
        },
        "approval_state": member.approval_state,
        "semantics": semantics,
        "class_ids": {key: [labels[item["label"]] for item in items] for key, items in semantics.items()},
    }


def _image_metadata(encoded):
    from core.io.image import get_exif_orientation

    digest = sha256(encoded)
    with _METADATA_LOCK:
        if digest in _METADATA_CACHE:
            _METADATA_CACHE.move_to_end(digest)
            return _METADATA_CACHE[digest].copy()
    with Image.open(BytesIO(encoded)) as image:
        width, height = ImageOps.exif_transpose(image).size
        metadata = {"encoded_format": image.format, "raw_width": image.width, "raw_height": image.height,
                    "width": width, "height": height, "exif_orientation": int(get_exif_orientation(image) or 1)}
    with _METADATA_LOCK:
        _METADATA_CACHE[digest] = metadata
        _METADATA_CACHE.move_to_end(digest)
        if len(_METADATA_CACHE) > _METADATA_CACHE_LIMIT:
            _METADATA_CACHE.popitem(last=False)
    return metadata.copy()


def validate_annotation(value, spec, member, image_bytes):
    value = _fields(value, ("schema_version", "stable_image_id", "coordinate_frame",
                            "image", "approval_state", "semantics", "class_ids"))
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise MaterializationError("unsupported_materialization_schema", "The annotation schema is unsupported.")
    if (value["stable_image_id"] != member.stable_image_id
            or value["coordinate_frame"] != "exif_transposed_pixels"
            or value["approval_state"] != member.approval_state):
        _corrupt("Annotation member state mismatch.")
    image = _fields(value["image"], ("encoded_format", "raw_width", "raw_height", "width", "height", "exif_orientation"))
    if (type(image["encoded_format"]) is not str
            or any(type(image[key]) is not int for key in image if key != "encoded_format")
            or image != _image_metadata(image_bytes)):
        _corrupt("Image geometry mismatch.")
    semantics = _fields(value["semantics"], ("boxes", "polygons"), ("coco_instance_groups",))
    labels = {item.label: item.class_id for item in spec.class_map}
    shape_fields = ("geometry", "label", "instance_id", "severity", "visibility", "confidence",
                    "repair_condition", "crack_type", "needs_review", "candidate_classes", "review_status", "provenance")
    for kind in ("boxes", "polygons"):
        if type(semantics[kind]) is not list:
            _corrupt("Geometry must be an array.")
        for item in semantics[kind]:
            _fields(item, shape_fields)
            if (type(item["label"]) is not str or item["label"] not in labels
                    or type(item["instance_id"]) is not int or item["instance_id"] < 0
                    or type(item["needs_review"]) is not bool
                    or item["review_status"] not in {"reviewed", "not_reviewed"}
                    or (item["needs_review"] and item["review_status"] != "reviewed")
                    or any(type(item[key]) is not str for key in ("severity", "visibility", "confidence", "repair_condition", "crack_type"))
                    or type(item["candidate_classes"]) is not list
                    or any(type(label) is not str for label in item["candidate_classes"])
                    or type(item["provenance"]) is not dict):
                _corrupt("Invalid annotation semantics.")
            geometry = item["geometry"]
            if kind == "boxes":
                if (type(geometry) is not list or len(geometry) != 4
                        or any(type(v) not in {int, float} or not math.isfinite(v) for v in geometry)
                        or geometry[2] <= geometry[0] or geometry[3] <= geometry[1]):
                    _corrupt("Invalid box geometry.")
            elif type(geometry) is not list or geometry != _canonical_ring(geometry):
                _corrupt("Invalid polygon geometry.")
        if semantics[kind] != sorted(semantics[kind], key=lambda item: canonical_json(item).decode("utf-8")):
            _corrupt("Noncanonical geometry order.")
    groups = semantics.get("coco_instance_groups")
    if groups is not None:
        if type(groups) is not list:
            _corrupt("Invalid COCO grouping.")
        rings = []
        for group in groups:
            _fields(group, ("label", "rings"))
            if group["label"] not in labels or type(group["rings"]) is not list or not group["rings"]:
                _corrupt("Invalid COCO group.")
            for ring in group["rings"]:
                if ring != _canonical_ring(ring):
                    _corrupt("Noncanonical group ring.")
                rings.append((group["label"], canonical_json(ring)))
            if group["rings"] != sorted(group["rings"], key=canonical_json):
                _corrupt("Noncanonical group ring order.")
        if groups != sorted(groups, key=lambda item: canonical_json(item).decode("utf-8")):
            _corrupt("Noncanonical group order.")
        if sorted(rings) != sorted((item["label"], canonical_json(item["geometry"])) for item in semantics["polygons"]):
            _corrupt("COCO grouping does not match polygons.")
    derived = {key: [labels[item["label"]] for item in items] for key, items in semantics.items()}
    if (type(value["class_ids"]) is not dict or value["class_ids"] != derived
            or any(type(ids) is not list or any(type(i) is not int for i in ids) for ids in value["class_ids"].values())):
        _corrupt("Class reference mismatch.")
    count = len(semantics["boxes"]) + len(semantics["polygons"])
    if count != member.annotation_count or (member.approval_state == "confirmed_empty" and count != 0):
        _corrupt("Annotation count mismatch.")
    if annotation_semantic_digest(semantics) != member.annotation_semantic_digest:
        _corrupt("Annotation semantic digest mismatch.")
    composed = raw_identity_digest(
        normalized_rel_path=member.normalized_source_path, image_sha256=sha256(image_bytes),
        annotation_digest=member.annotation_semantic_digest, class_map_digest=spec.class_map_digest,
        source_layout=member.source_layout, schema_version=spec.raw_identity_schema_version,
    )
    if composed != member.expected_raw_identity:
        _corrupt("Raw identity recomposition mismatch.")


def _read_file(path: Path, *, expected_size=None) -> bytes:
    before = inspect_path(path)
    if before is None or not stat.S_ISREG(before.st_mode):
        _corrupt("A snapshot payload file is missing or unsafe.")
    if expected_size is not None and before.st_size != expected_size:
        _corrupt("Payload byte integrity mismatch.")
    with path.open("rb") as handle:
        info = os.fstat(handle.fileno())
        if (info.st_dev, info.st_ino, info.st_size) != (before.st_dev, before.st_ino, before.st_size):
            _corrupt("A snapshot file changed during opening.")
        value = handle.read() if expected_size is None else handle.read(expected_size + 1)
    after = inspect_path(path)
    if after is None or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != (
            before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns):
        _corrupt("A snapshot file changed during reading.")
    return value


def _verify_file_bytes(encoded, descriptor):
    if len(encoded) != descriptor.byte_size or sha256(encoded) != descriptor.sha256:
        _corrupt("Payload byte integrity mismatch.")


def _verify_payloads(path, descriptors):
    def verify(descriptor):
        data = _read_file(path / descriptor.relative_path, expected_size=descriptor.byte_size)
        _verify_file_bytes(data, descriptor)

    pending = iter(descriptors)
    while batch := tuple(islice(pending, 4 * _HASH_WORKERS)):
        if len(batch) < _HASH_WORKERS:
            for descriptor in batch:
                verify(descriptor)
            continue
        futures = []
        try:
            for descriptor in batch:
                if descriptor.byte_size <= _MAX_PARALLEL_PAYLOAD_BYTES:
                    futures.append(_HASH_POOL.submit(verify, descriptor))
                else:
                    verify(descriptor)
            for future in futures:
                future.result()
        finally:
            for future in futures:
                future.cancel()
            wait(futures)


def _inventory(root: Path):
    files, directories = set(), set()

    def visit(path):
        for child in path.iterdir():
            info = inspect_path(child)
            relative = child.relative_to(root).as_posix()
            if info is not None and stat.S_ISDIR(info.st_mode):
                directories.add(relative)
                visit(child)
            elif info is not None and stat.S_ISREG(info.st_mode):
                files.add(relative)
            else:
                _corrupt("Unsafe snapshot entry.")

    visit(root)
    return files, directories


def verify_snapshot_directory(path: Path, expected_id: str) -> MaterializedSnapshot:
    """Verify a complete stage or final directory against an expected ID."""
    try:
        info = inspect_path(path)
        if info is None or not stat.S_ISDIR(info.st_mode):
            _corrupt("The snapshot directory is missing.")
        if any(inspect_path(path / name) is not None for name in SNAPSHOT_RECLAMATION_MARKERS):
            raise MaterializationError("snapshot_reclaimed", "The frozen snapshot was reclaimed or cleanup is incomplete.")
        manifest_bytes = _read_file(path / "manifest.json")
        manifest = manifest_from_dict(decode_json(manifest_bytes))
        if manifest.snapshot_id != expected_id:
            _corrupt("Snapshot directory identity mismatch.")
        spec_bytes = _read_file(path / "spec.json")
        decode_json(spec_bytes)
        spec = snapshot_spec_from_json(spec_bytes)
        validate_snapshot_spec(spec)
        if canonical_json(spec.to_dict()) != spec_bytes:
            _corrupt("The embedded spec must use its canonical value encoding.")
        if (manifest.spec_digest != spec.spec_digest or manifest.class_map_digest != spec.class_map_digest
                or manifest.summary != spec.summary or len(manifest.members) != len(spec.members)):
            _corrupt("Embedded spec mismatch.")
        expected_paths = {"spec.json"}
        expected_dirs = {"m"}
        for member, selected in zip(manifest.members, spec.members):
            prefix = "m/" + selected.stable_image_id
            if (member.stable_image_id != selected.stable_image_id
                    or member.normalized_source_path != selected.normalized_rel_path
                    or member.expected_raw_identity != selected.current_raw_identity
                    or member.approval_state != selected.approval_state
                    or member.annotation_count != selected.annotation_count
                    or member.image_path != prefix + "/image.bin"
                    or member.annotation_path != prefix + "/annotation.json"):
                _corrupt("Member mapping/order mismatch.")
            expected_paths.update((member.image_path, member.annotation_path))
            expected_dirs.add(prefix)
        descriptors = {item.relative_path: item for item in manifest.files}
        if "composition.json" in descriptors:
            from .composition_snapshot import read_receipt
            expected_paths.add("composition.json")
            read_receipt(MaterializedSnapshot(path, manifest, spec))
        if set(descriptors) != expected_paths:
            _corrupt("Payload inventory mismatch.")
        actual_files, actual_dirs = _inventory(path)
        if actual_files != expected_paths | {"manifest.json"} or actual_dirs != expected_dirs:
            _corrupt("Unexpected or missing snapshot entries.")
        if (manifest.payload_file_count != len(descriptors)
                or manifest.payload_byte_count != sum(item.byte_size for item in manifest.files)):
            _corrupt("Payload aggregates mismatch.")
        _verify_file_bytes(spec_bytes, descriptors["spec.json"])
        for member in manifest.members:
            # The inventory above binds these names to canonical member paths.
            # _read_file checks all ancestors before and after each read.
            image_bytes = _read_file(path / member.image_path)
            annotation_bytes = _read_file(path / member.annotation_path)
            _verify_file_bytes(image_bytes, descriptors[member.image_path])
            _verify_file_bytes(annotation_bytes, descriptors[member.annotation_path])
            annotation = decode_json(annotation_bytes)
            validate_annotation(annotation, spec, member, image_bytes)
        _verify_payloads(path, manifest.files)
        if _read_file(path / "manifest.json") != manifest_bytes or _inventory(path) != (actual_files, actual_dirs):
            _corrupt("Snapshot entries changed during verification.")
        return MaterializedSnapshot(path, manifest, spec)
    except MaterializationError:
        raise
    except (TrainerPathError, SnapshotSpecError, OSError, ValueError, TypeError, KeyError,
            IndexError, AttributeError, OverflowError, RecursionError, SyntaxError, Image.DecompressionBombError) as exc:
        raise MaterializationError("snapshot_corrupt", "The materialized snapshot could not be verified.") from exc


def load_materialized_snapshot(root, snapshot_id: str) -> MaterializedSnapshot:
    if type(snapshot_id) is not str or not _DIGEST.fullmatch(snapshot_id):
        raise MaterializationError("unsafe_path", "Snapshot IDs must be lowercase SHA-256 digests.")
    try:
        root = validate_training_root(root)
        path = snapshot_base(root) / snapshot_id
        try:
            info = inspect_path(path)
        except TrainerPathError as exc:
            raise MaterializationError("snapshot_corrupt", "The stored snapshot path is unsafe.") from exc
        if info is None:
            raise MaterializationError("snapshot_not_found", "The requested snapshot does not exist.")
        return verify_snapshot_directory(path, snapshot_id)
    except TrainerPathError as exc:
        raise MaterializationError("unsafe_path", "Trainer storage could not be inspected safely.") from exc

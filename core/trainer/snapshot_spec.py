"""Immutable logical specifications for approved app-output membership."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import re

from .output_identity import (
    RAW_IDENTITY_SCHEMA_VERSION,
    RawOutputValidationError,
    class_map_digest,
    normalize_rel_path,
)
from .output_inventory import (
    InventoryBuild,
    InventoryError,
    StaleInventoryError,
    build_inventory_with,
    ordered_inventory_rows,
)
from .readiness import APPROVED_FOR_TRAINING, CONFIRMED_EMPTY, content_record_key


SNAPSHOT_SPEC_SCHEMA_VERSION = 1
SNAPSHOT_SPEC_DOMAIN = "trainer_snapshot_spec_v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class SnapshotSpecError(ValueError):
    """Snapshot specification input or value failed validation."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SnapshotClass:
    class_id: int
    label: str

    def to_dict(self) -> dict[str, object]:
        return {"class_id": self.class_id, "label": self.label}


@dataclass(frozen=True)
class SnapshotMember:
    stable_image_id: str
    normalized_rel_path: str
    current_raw_identity: str
    adopted_identity: str
    approved_identity: str
    lifecycle_state: str
    approval_state: str
    annotation_count: int
    class_map_digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "stable_image_id": self.stable_image_id,
            "normalized_rel_path": self.normalized_rel_path,
            "current_raw_identity": self.current_raw_identity,
            "adopted_identity": self.adopted_identity,
            "approved_identity": self.approved_identity,
            "lifecycle_state": self.lifecycle_state,
            "approval_state": self.approval_state,
            "annotation_count": self.annotation_count,
            "class_map_digest": self.class_map_digest,
        }


@dataclass(frozen=True)
class SnapshotSummary:
    member_count: int
    annotation_count_total: int
    confirmed_empty_count: int
    class_count: int

    def to_dict(self) -> dict[str, int]:
        return {
            "member_count": self.member_count,
            "annotation_count_total": self.annotation_count_total,
            "confirmed_empty_count": self.confirmed_empty_count,
            "class_count": self.class_count,
        }


@dataclass(frozen=True)
class SnapshotSpec:
    schema_version: int
    raw_identity_schema_version: int
    spec_id: str
    spec_digest: str
    class_map_digest: str
    class_map: tuple[SnapshotClass, ...]
    members: tuple[SnapshotMember, ...]
    summary: SnapshotSummary
    created_at: str
    app_version: str | None = None

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema_version": self.schema_version,
            "raw_identity_schema_version": self.raw_identity_schema_version,
            "spec_id": self.spec_id,
            "spec_digest": self.spec_digest,
            "class_map_digest": self.class_map_digest,
            "class_map": [item.to_dict() for item in self.class_map],
            "members": [item.to_dict() for item in self.members],
            "summary": self.summary.to_dict(),
            "created_at": self.created_at,
        }
        if self.app_version is not None:
            result["app_version"] = self.app_version
        return result


def _canonical_json(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise SnapshotSpecError("invalid_spec", "The snapshot specification is not canonical JSON data.") from exc


def _semantic_payload(
    *,
    schema_version: int,
    raw_identity_schema_version: int,
    class_map_digest_value: str,
    class_map: Sequence[SnapshotClass],
    members: Sequence[SnapshotMember],
    summary: SnapshotSummary,
) -> dict[str, object]:
    return {
        "domain": SNAPSHOT_SPEC_DOMAIN,
        "schema_version": schema_version,
        "raw_identity_schema_version": raw_identity_schema_version,
        "class_map_digest": class_map_digest_value,
        "class_map": [item.to_dict() for item in class_map],
        "members": [item.to_dict() for item in members],
        "summary": summary.to_dict(),
    }


def _semantic_digest(
    *,
    schema_version: int,
    raw_identity_schema_version: int,
    class_map_digest_value: str,
    class_map: Sequence[SnapshotClass],
    members: Sequence[SnapshotMember],
    summary: SnapshotSummary,
) -> str:
    payload = _semantic_payload(
        schema_version=schema_version,
        raw_identity_schema_version=raw_identity_schema_version,
        class_map_digest_value=class_map_digest_value,
        class_map=class_map,
        members=members,
        summary=summary,
    )
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _summary_for(
    members: Sequence[SnapshotMember], class_map: Sequence[SnapshotClass]
) -> SnapshotSummary:
    return SnapshotSummary(
        member_count=len(members),
        annotation_count_total=sum(member.annotation_count for member in members),
        confirmed_empty_count=sum(
            member.approval_state == CONFIRMED_EMPTY for member in members
        ),
        class_count=len(class_map),
    )


def _raise_spec_error(code: str, message: str) -> None:
    raise SnapshotSpecError(code, message)


def validate_snapshot_spec(spec: SnapshotSpec) -> None:
    """Validate a frozen value, including its derived summary and digest."""
    if not isinstance(spec, SnapshotSpec):
        _raise_spec_error("invalid_spec", "A SnapshotSpec value is required.")
    if type(spec.schema_version) is not int or spec.schema_version != SNAPSHOT_SPEC_SCHEMA_VERSION:
        _raise_spec_error("unknown_schema", "The snapshot specification schema is unsupported.")
    if (
        type(spec.raw_identity_schema_version) is not int
        or spec.raw_identity_schema_version != RAW_IDENTITY_SCHEMA_VERSION
    ):
        _raise_spec_error("unknown_raw_identity_schema", "The raw identity schema is unsupported.")
    if not isinstance(spec.class_map, tuple) or not isinstance(spec.members, tuple):
        _raise_spec_error("invalid_spec", "Snapshot class map and members must be immutable tuples.")
    if not isinstance(spec.summary, SnapshotSummary):
        _raise_spec_error("invalid_summary", "The snapshot summary is invalid.")
    if any(
        type(value) is not int or value < 0
        for value in (
            spec.summary.member_count,
            spec.summary.annotation_count_total,
            spec.summary.confirmed_empty_count,
            spec.summary.class_count,
        )
    ):
        _raise_spec_error("invalid_summary", "Snapshot summary values must be nonnegative integers.")
    if not isinstance(spec.class_map_digest, str) or not _SHA256_RE.fullmatch(spec.class_map_digest):
        _raise_spec_error("invalid_class_map", "The class-map digest is malformed.")

    labels: list[str] = []
    for index, item in enumerate(spec.class_map):
        if (
            not isinstance(item, SnapshotClass)
            or type(item.class_id) is not int
            or item.class_id != index
            or not isinstance(item.label, str)
            or not item.label
            or item.label != item.label.strip()
        ):
            _raise_spec_error("invalid_class_map", "The ordered class map is invalid.")
        labels.append(item.label)
    try:
        expected_class_digest = class_map_digest(labels)
    except RawOutputValidationError as exc:
        raise SnapshotSpecError("invalid_class_map", str(exc)) from exc
    if expected_class_digest != spec.class_map_digest:
        _raise_spec_error("class_map_mismatch", "The frozen class-map digest does not match its labels.")

    if not spec.members:
        _raise_spec_error("empty_membership", "A snapshot specification requires at least one member.")
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    seen_raw_identities: set[str] = set()
    for member in spec.members:
        if not isinstance(member, SnapshotMember):
            _raise_spec_error("invalid_member", "A snapshot member is invalid.")
        if not isinstance(member.stable_image_id, str) or not _SHA256_RE.fullmatch(member.stable_image_id):
            _raise_spec_error("invalid_member", "A stable image ID is malformed.")
        if not isinstance(member.current_raw_identity, str) or not _SHA256_RE.fullmatch(
            member.current_raw_identity
        ):
            _raise_spec_error("invalid_member", "A current raw identity is malformed.")
        if (
            not isinstance(member.adopted_identity, str)
            or not _SHA256_RE.fullmatch(member.adopted_identity)
            or not isinstance(member.approved_identity, str)
            or not _SHA256_RE.fullmatch(member.approved_identity)
        ):
            _raise_spec_error("invalid_member", "An adoption or approval identity is malformed.")
        if not isinstance(member.class_map_digest, str) or not _SHA256_RE.fullmatch(member.class_map_digest):
            _raise_spec_error("invalid_member", "A member class-map digest is malformed.")
        if not isinstance(member.normalized_rel_path, str):
            _raise_spec_error("invalid_member", "A member path must be a normalized relative path.")
        try:
            normalized_path = normalize_rel_path(member.normalized_rel_path)
        except RawOutputValidationError as exc:
            raise SnapshotSpecError("invalid_member", "A member path is unsafe.") from exc
        if normalized_path != member.normalized_rel_path:
            _raise_spec_error("invalid_member", "A member path is not normalized.")
        if member.stable_image_id != content_record_key(normalized_path):
            _raise_spec_error("invalid_member", "A stable image ID does not match its relative path.")
        if (
            member.current_raw_identity != member.adopted_identity
            or member.current_raw_identity != member.approved_identity
        ):
            _raise_spec_error("identity_mismatch", "Current, adopted, and approved identities must match.")
        if member.lifecycle_state != "approved":
            _raise_spec_error("ineligible_member", "Every snapshot member must currently be eligible.")
        if not isinstance(member.approval_state, str) or member.approval_state not in {
            APPROVED_FOR_TRAINING,
            CONFIRMED_EMPTY,
        }:
            _raise_spec_error("invalid_approval_state", "A snapshot member has an unsupported approval state.")
        if type(member.annotation_count) is not int or member.annotation_count < 0:
            _raise_spec_error("invalid_member", "Annotation count must be a nonnegative integer.")
        if member.approval_state == CONFIRMED_EMPTY and member.annotation_count != 0:
            _raise_spec_error("approval_mode_mismatch", "Confirmed-empty members must have zero annotations.")
        if member.approval_state == APPROVED_FOR_TRAINING and member.annotation_count == 0:
            _raise_spec_error("approval_mode_mismatch", "Approved training members must contain annotations.")
        if member.class_map_digest != spec.class_map_digest:
            _raise_spec_error("class_map_mismatch", "A member identity uses a different class map.")
        if member.stable_image_id in seen_ids:
            _raise_spec_error("duplicate_id", "Duplicate stable image IDs are not allowed.")
        if normalized_path in seen_paths:
            _raise_spec_error("duplicate_path", "Duplicate normalized member paths are not allowed.")
        if member.current_raw_identity in seen_raw_identities:
            _raise_spec_error("duplicate_raw_identity", "Duplicate raw identities are not allowed.")
        seen_ids.add(member.stable_image_id)
        seen_paths.add(normalized_path)
        seen_raw_identities.add(member.current_raw_identity)

    ordered = ordered_inventory_rows([member.to_dict() for member in spec.members])
    if [row["stable_image_id"] for row in ordered] != [
        member.stable_image_id for member in spec.members
    ]:
        _raise_spec_error("noncanonical_order", "Snapshot members are not in canonical path order.")

    if spec.summary != _summary_for(spec.members, spec.class_map):
        _raise_spec_error("invalid_summary", "The snapshot summary does not match its members.")
    if not isinstance(spec.created_at, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)", spec.created_at
    ):
        _raise_spec_error("invalid_spec", "Creation time must be a timezone-aware ISO datetime.")
    try:
        if datetime.fromisoformat(spec.created_at).utcoffset() is None:
            raise ValueError("naive timestamp")
    except ValueError as exc:
        raise SnapshotSpecError("invalid_spec", "Creation time must be a timezone-aware ISO datetime.") from exc
    if spec.app_version is not None and not isinstance(spec.app_version, str):
        _raise_spec_error("invalid_metadata", "Application version must be a string when provided.")

    expected_digest = _semantic_digest(
        schema_version=spec.schema_version,
        raw_identity_schema_version=spec.raw_identity_schema_version,
        class_map_digest_value=spec.class_map_digest,
        class_map=spec.class_map,
        members=spec.members,
        summary=spec.summary,
    )
    if (
        not isinstance(spec.spec_digest, str)
        or not isinstance(spec.spec_id, str)
        or spec.spec_digest != expected_digest
        or spec.spec_id != expected_digest
    ):
        _raise_spec_error("digest_mismatch", "The snapshot specification digest is invalid.")


def _validate_selection_ids(stable_image_ids: Sequence[str]) -> tuple[str, ...]:
    if (
        not isinstance(stable_image_ids, Sequence)
        or isinstance(stable_image_ids, (str, bytes))
        or not stable_image_ids
    ):
        _raise_spec_error("empty_selection", "At least one stable image ID is required.")
    values = tuple(stable_image_ids)
    if any(not isinstance(value, str) or not _SHA256_RE.fullmatch(value) for value in values):
        _raise_spec_error("invalid_stable_image_id", "Stable image IDs must be lowercase SHA-256 digests.")
    if len(set(values)) != len(values):
        _raise_spec_error("duplicate_selection", "Duplicate selected IDs are not allowed.")
    return values


def _spec_from_inventory(
    inventory: InventoryBuild,
    *,
    expected_inventory_token: str,
    selected_ids: tuple[str, ...],
    created_at: str,
    app_version: str | None,
) -> SnapshotSpec:
    if inventory.inventory_token != expected_inventory_token:
        raise StaleInventoryError()

    candidates = {row["stable_image_id"]: row for row in inventory.items}
    selected_rows = []
    for stable_id in selected_ids:
        row = candidates.get(stable_id)
        if row is None:
            _raise_spec_error("unknown_stable_image_id", "A selected stable image ID is not in the current inventory.")
        if row.get("eligible") is not True or row.get("state") != "approved":
            _raise_spec_error("ineligible_selection", "Every selected image must currently be eligible.")
        selected_rows.append(row)

    try:
        labels = tuple(inventory.class_labels)
        map_digest = class_map_digest(labels)
    except RawOutputValidationError as exc:
        raise SnapshotSpecError("invalid_class_map", str(exc)) from exc
    class_map = tuple(SnapshotClass(class_id=index, label=label) for index, label in enumerate(labels))

    members: list[SnapshotMember] = []
    for row in ordered_inventory_rows(selected_rows):
        values = (
            row.get("current_raw_identity"),
            row.get("adopted_identity"),
            row.get("approved_identity"),
        )
        if any(not isinstance(value, str) for value in values) or len(set(values)) != 1:
            _raise_spec_error("identity_mismatch", "Current, adopted, and approved identities must match.")
        count = row.get("annotation_count")
        if type(count) is not int or count < 0:
            _raise_spec_error("invalid_member", "An eligible member must have an annotation count.")
        if row.get("class_map_digest") != map_digest:
            _raise_spec_error("class_map_mismatch", "The current class map differs from inventory identity.")
        members.append(
            SnapshotMember(
                stable_image_id=row["stable_image_id"],
                normalized_rel_path=row["normalized_rel_path"],
                current_raw_identity=values[0],
                adopted_identity=values[1],
                approved_identity=values[2],
                lifecycle_state=row["state"],
                approval_state=row.get("approval_state"),
                annotation_count=count,
                class_map_digest=map_digest,
            )
        )

    summary = _summary_for(members, class_map)
    digest = _semantic_digest(
        schema_version=SNAPSHOT_SPEC_SCHEMA_VERSION,
        raw_identity_schema_version=RAW_IDENTITY_SCHEMA_VERSION,
        class_map_digest_value=map_digest,
        class_map=class_map,
        members=members,
        summary=summary,
    )
    spec = SnapshotSpec(
        schema_version=SNAPSHOT_SPEC_SCHEMA_VERSION,
        raw_identity_schema_version=RAW_IDENTITY_SCHEMA_VERSION,
        spec_id=digest,
        spec_digest=digest,
        class_map_digest=map_digest,
        class_map=class_map,
        members=tuple(members),
        summary=summary,
        created_at=created_at,
        app_version=app_version,
    )
    validate_snapshot_spec(spec)
    return spec


def create_snapshot_spec(
    session,
    *,
    inventory_token: str,
    stable_image_ids: Sequence[str],
    created_at: str | None = None,
    app_version: str | None = None,
) -> SnapshotSpec:
    """Create an inert spec from one fresh, content-verified inventory build."""
    selected_ids = _validate_selection_ids(stable_image_ids)
    if not isinstance(inventory_token, str) or not _SHA256_RE.fullmatch(inventory_token):
        _raise_spec_error("invalid_inventory_token", "The inventory token is malformed.")
    timestamp = datetime.now(timezone.utc).isoformat() if created_at is None else created_at

    def finalize(inventory: InventoryBuild) -> SnapshotSpec:
        return _spec_from_inventory(
            inventory,
            expected_inventory_token=inventory_token,
            selected_ids=selected_ids,
            created_at=timestamp,
            app_version=app_version,
        )

    result = build_inventory_with(session, finalize)
    if not isinstance(result, SnapshotSpec):
        raise InventoryError("invalid_inventory", "Snapshot construction returned an invalid value.")
    return result


def create_selected_snapshot_spec(session, *, dataset_binding, members,
                                  created_at=None, app_version=None):
    """Explicit selection contract, independent of the advisory browsing index.

    A change to an unrelated annotation does not invalidate an explicit subset.
    The active session, physical aliases, fresh content, class map and approvals
    are checked with the same authoritative validators as the old inventory API.
    The resulting immutable spec and publication contract are unchanged.
    """
    return _selected_spec(session, dataset_binding=dataset_binding, members=members,
                          created_at=created_at, app_version=app_version)[0]


def _selected_spec(session, *, dataset_binding, members, created_at=None, app_version=None,
                   capture=False, binding=None):
    """Build the spec, optionally retaining evidence for immediate held-out publication."""
    from .output_inventory import (capture_session_binding, validate_session_binding,
                                   _assert_no_physical_aliases, validate_image_aliases,
                                   InventoryReadContext, _item, _token)
    from .readiness import AppOutputLifecycle, dataset_lifecycle_lock
    from .output_identity import capture_app_output
    from .held_out import is_held_out
    from .paths import validate_source_components
    from core.io.data_loader import annotation_read_context

    if not isinstance(members, (list, tuple)) or not members:
        _raise_spec_error("empty_selection", "At least one member is required.")
    for member in members:
        if (type(member) is not dict or set(member) != {"stable_image_id", "current_raw_identity", "approval_state"}
                or not isinstance(member["current_raw_identity"], str)
                or not _SHA256_RE.fullmatch(member["current_raw_identity"])
                or member["approval_state"] not in (APPROVED_FOR_TRAINING, CONFIRMED_EMPTY)):
            _raise_spec_error("invalid_member", "An expected member identity and approval are required.")
    ids = _validate_selection_ids([member["stable_image_id"] for member in members])
    binding = capture_session_binding(session) if binding is None else binding
    if binding is None:
        raise InventoryError("no_dataset", "No dataset loaded.")
    if binding.binding != dataset_binding:
        raise StaleInventoryError()
    validate_session_binding(session, binding)
    if capture:
        for path in binding.normalized_paths:
            validate_source_components(path)
        validate_image_aliases(binding)
    else:
        _assert_no_physical_aliases(binding.dataset_root, binding.normalized_paths)
    by_id = {content_record_key(path): (i, path) for i, path in enumerate(binding.normalized_paths)}
    context = InventoryReadContext(binding.dataset_root)
    service = AppOutputLifecycle(binding.dataset_root, binding.labels)
    rows = []
    captured = {}
    with annotation_read_context(context):
        for expected in members:
            selected = by_id.get(expected["stable_image_id"])
            if selected is None:
                raise StaleInventoryError()
            image_id, path = selected
            if capture and not is_held_out(path):
                _raise_spec_error("invalid_member", "Held-out freezing accepts only test-folder images.")
            try:
                if capture:
                    with dataset_lifecycle_lock(binding.dataset_root):
                        evidence = capture_app_output(binding.dataset_root, path, binding.labels,
                                                      read_context=context)
                        status = service._status_from_identity(path, evidence.identity, read_context=context)
                    captured[expected["stable_image_id"]] = evidence
                else:
                    status = service.status(path, read_context=context)
            finally:
                context.release_member_buffers(path)
            row = _item(image_id, path, status)
            if (not row["eligible"] or row["state"] != "approved"
                    or row["current_raw_identity"] != expected["current_raw_identity"]
                    or row["approval_state"] != expected["approval_state"]):
                raise StaleInventoryError()
            rows.append(row)
    token = _token(binding.binding, rows)
    selection = InventoryBuild(binding.binding, token, binding.labels, tuple(rows), {}, {})
    spec = _spec_from_inventory(selection, expected_inventory_token=token, selected_ids=ids,
                                created_at=created_at or datetime.now(timezone.utc).isoformat(),
                                app_version=app_version)
    validate_session_binding(session, binding)
    context.verify_cached_inputs()
    validate_session_binding(session, binding)
    return spec, (tuple(captured[member.stable_image_id] for member in spec.members), context) if capture else None


def _exact_fields(value, required, optional=()):
    if type(value) is not dict or not set(required) <= value.keys() or value.keys() - set(required) - set(optional):
        raise SnapshotSpecError("invalid_spec", "Unexpected or missing snapshot fields.")
    return value


def snapshot_spec_from_dict(value: object) -> SnapshotSpec:
    """Decode an untrusted value without coercion or extra fields."""
    required = ("schema_version", "raw_identity_schema_version", "spec_id", "spec_digest",
                "class_map_digest", "class_map", "members", "summary", "created_at")
    data = _exact_fields(value, required, ("app_version",))
    if type(data["class_map"]) is not list or type(data["members"]) is not list:
        raise SnapshotSpecError("invalid_spec", "Class map and members must be arrays.")
    if "app_version" in data and data["app_version"] is not None and type(data["app_version"]) is not str:
        raise SnapshotSpecError("invalid_spec", "Application version must be a string.")
    classes = tuple(SnapshotClass(**_exact_fields(item, ("class_id", "label"))) for item in data["class_map"])
    member_fields = tuple(SnapshotMember.__dataclass_fields__)
    members = tuple(SnapshotMember(**_exact_fields(item, member_fields)) for item in data["members"])
    summary = SnapshotSummary(**_exact_fields(data["summary"], tuple(SnapshotSummary.__dataclass_fields__)))
    spec = SnapshotSpec(**{key: data[key] for key in required if key not in {"class_map", "members", "summary"}},
                        class_map=classes, members=members, summary=summary, app_version=data.get("app_version"))
    validate_snapshot_spec(spec)
    return spec


def snapshot_spec_from_json(encoded: bytes) -> SnapshotSpec:
    """Reject duplicate keys in durable JSON before decoding the value."""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise SnapshotSpecError("invalid_spec", "Duplicate snapshot JSON key.")
            result[key] = value
        return result

    try:
        value = json.loads(encoded.decode("utf-8"), object_pairs_hook=pairs,
                           parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))
        return snapshot_spec_from_dict(value)
    except SnapshotSpecError:
        raise
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise SnapshotSpecError("invalid_spec", "Snapshot JSON is invalid.") from exc

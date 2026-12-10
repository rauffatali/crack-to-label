"""Explicit bounded reapproval of reviewed saved application output.

The candidate index is never an approval authority. Every requested member
is freshly decoded and validated; exact byte proofs are checked before any
write. Old approvals are cleared before replacing content records.
"""
from datetime import datetime, timezone

from core.io.data_loader import annotation_read_context
from core.trainer import output_inventory as inv, readiness as r
from core.trainer.output_identity import RawOutputValidationError
from core.trainer.held_out import is_held_out

MAX_MEMBERS = 20
MAX_HELD_OUT_MEMBERS = 95


def _manifest_payload(approvals):
    # Preserve the records of unselected images. Unversioned v1 entries
    # remain legacy and cannot confer a v2 approval.
    records = {key: (value if value.get("schema_version") in (1, 2)
                     else {**value, "schema_version": 1})
               for key, value in approvals.items()}
    return {"schema_version": r.APPROVAL_MANIFEST_SCHEMA_VERSION,
            "approvals": {key: records[key] for key in sorted(records)}}


def approve_reviewed(session, binding, dataset_binding, members, *, purpose="training"):
    if binding is None:
        raise inv.InventoryError("no_dataset", "No dataset loaded.")
    if binding.binding != dataset_binding:
        raise inv.StaleInventoryError()
    by_id = {r.content_record_key(path): (i, path)
             for i, path in enumerate(binding.normalized_paths)}
    ids = [member.stable_image_id for member in members]
    limit = MAX_HELD_OUT_MEMBERS if purpose == "held_out_evaluation" else MAX_MEMBERS
    if not 1 <= len(ids) <= limit or len(set(ids)) != len(ids):
        raise r.LifecycleError("invalid_selection", f"Select between 1 and {limit} distinct reviewed images.")
    for stable_id in ids:
        selected = by_id.get(stable_id)
        if selected is None:
            raise inv.StaleInventoryError()
        if purpose == "training" and is_held_out(selected[1]):
            raise r.LifecycleError("held_out_image", "Test-folder images are excluded from training approval.")
        if purpose == "held_out_evaluation" and not is_held_out(selected[1]):
            raise r.LifecycleError("not_held_out_image", "Held-out approval accepts only test-folder images.")
        if purpose not in ("training", "held_out_evaluation"):
            raise r.LifecycleError("invalid_selection", "Unknown approval purpose.")

    root = binding.dataset_root
    service = r.AppOutputLifecycle(root, binding.labels)
    context = inv.InventoryReadContext(root)
    groups = {}
    ready = []
    failed = []
    # Match the materialization lock ordering: lifecycle first, session
    # binding guard only at publication. Do not hold session._lock while
    # waiting for a producer or decoding all the selected inputs.
    with r.dataset_lifecycle_lock(root):
        with annotation_read_context(context):
            for member in members:
                image_id, path = by_id[member.stable_image_id]
                try:
                    raw = service.current_identity(path, read_context=context)
                    if raw.raw_identity_digest != member.expected_raw_identity:
                        raise r.LifecycleConflictError()
                    if member.state == r.APPROVED_FOR_TRAINING:
                        if raw.annotation_count <= 0:
                            raise r.LifecycleError("approval_mode_mismatch", "Use confirmed empty for an image with no annotations.")
                        if raw.has_unresolved_review:
                            raise r.LifecycleError("review_required", "Resolve annotations marked for review before approval.")
                        if raw.invalid_labels:
                            raise r.LifecycleError("invalid_labels", "Annotations must resolve through the current class map.")
                    elif raw.annotation_count != 0:
                        raise r.LifecycleError("approval_mode_mismatch", "Only valid empty output can be confirmed empty.")
                    content = r._read_content(root, path, context, allow_legacy=True)
                    if content is not None and content["schema_version"] == r.CONTENT_RECORD_SCHEMA_VERSION:
                        r._assert_content_current(content, raw)
                    manifest, legacy = r._read_approval_manifest(root, path, context)
                    manifest_path = r.approval_manifest_path(root, path, context)
                    next_content = r._content_record(raw)
                    previous = manifest["approvals"].get(path)
                    unchanged = (content == next_content and not legacy
                                 and r._valid_approval_record(previous)
                                 and previous["approved_identity_digest"] == raw.raw_identity_digest
                                 and previous["state"] == member.state)
                    if not unchanged:
                        group = groups.setdefault(manifest_path, {"manifest": manifest, "pending": []})
                        group["pending"].append((path, content, next_content, {
                            "schema_version": r.APPROVAL_MANIFEST_SCHEMA_VERSION,
                            "state": member.state,
                            "approved_identity_digest": raw.raw_identity_digest,
                            "approved_at": datetime.now(timezone.utc).isoformat(),
                        }))
                    identity = raw.raw_identity_digest
                    ready.append(inv._item(image_id, path, r.LifecycleStatus(
                        stable_image_id=member.stable_image_id,
                        normalized_rel_path=path,
                        current_raw_identity=identity, adopted_identity=identity,
                        approved_identity=identity, state="approved", reason_code=None,
                        eligible=True, annotation_count=raw.annotation_count,
                        class_map_digest=raw.class_map_digest, approval_state=member.state,
                    )))
                except (RawOutputValidationError, r.LifecycleError) as exc:
                    failed.append({"stable_image_id": member.stable_image_id,
                                   "code": exc.code, "message": str(exc)})
                finally:
                    context.release_member_buffers(path)

        context.verify_cached_inputs()
        with session._lock:
            inv.validate_session_binding(session, binding)
            for manifest_path, group in groups.items():
                previous = group["manifest"]
                pending = group["pending"]
                approvals = dict(previous["approvals"])
                for path, _old, _new, _approval in pending:
                    approvals.pop(path, None)
                cleared = _manifest_payload(approvals)
                if cleared != previous:
                    # Fail closed if interrupted before content replacement.
                    r._write_json_atomic(manifest_path, cleared, root)
                for path, old, new, approval in pending:
                    if old != new:
                        r._write_json_atomic(r.content_record_path(root, path), new, root)
                    approvals[path] = approval
                final = _manifest_payload(approvals)
                r._write_json_atomic(manifest_path, final, root)
                # Atomic writes are checked for exact persisted record parity
                # without repeating image decoding. The gallery then refreshes.
                if r._read_json(manifest_path, root) != final:
                    raise r.LifecycleError("metadata_write_failed", "Approval metadata could not be verified after writing.")
                for path, _old, new, _approval in pending:
                    if r._read_content(root, path) != new:
                        raise r.LifecycleError("metadata_write_failed", "Content metadata could not be verified after writing.")
    return {"items": ready, "failed": failed}

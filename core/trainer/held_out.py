"""Explicit test-folder workflow, separate from training submission admission.

Folder classification is a convenience policy, not evidence of independence.
The existing independent-dataset provider verifies image and member overlap.
"""
from . import training_run as domain


def is_held_out(path):
    return any(part.casefold() in ("test", "testing") for part in path.split("/")[:-1])


def assert_training_members(members):
    if any(is_held_out(member.normalized_rel_path) for member in members):
        domain._fail("provider_preflight_failed")


def read_candidates(session, binding):
    from . import output_inventory as inv
    from .candidate_index import scan_batch, validate_scan_session
    from .candidate_read_context import CandidateReadContext
    if binding is None:
        raise inv.InventoryError("no_dataset", "No dataset loaded.")
    ordered = sorted(((i, path) for i, path in enumerate(binding.normalized_paths) if is_held_out(path)),
                     key=lambda row: (row[1].casefold(), row[1]))
    def check():
        validate_scan_session(session, binding)
    result = scan_batch(binding, ordered, {}, CandidateReadContext(binding.dataset_root),
                        check_cancel=check)
    inv.validate_session_binding(session, binding)
    return {"dataset_binding": binding.binding, "total_test_images": len(ordered),
            "items": [row for row, _ in result.rows if row is not None]}

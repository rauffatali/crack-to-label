from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import unittest
from unittest.mock import patch

from core.trainer.output_identity import RAW_IDENTITY_SCHEMA_VERSION, class_map_digest
from core.trainer.output_inventory import InventoryBuild
from core.trainer.readiness import APPROVED_FOR_TRAINING, CONFIRMED_EMPTY, content_record_key
from core.trainer import snapshot_spec
from core.trainer.snapshot_spec import (
    SNAPSHOT_SPEC_SCHEMA_VERSION,
    SnapshotClass,
    SnapshotMember,
    SnapshotSpec,
    SnapshotSpecError,
    SnapshotSummary,
    create_snapshot_spec,
    validate_snapshot_spec,
    snapshot_spec_from_dict,
    snapshot_spec_from_json,
)


class SnapshotSpecTests(unittest.TestCase):
    token = "f" * 64

    @staticmethod
    def row(
        path: str,
        raw_identity: str,
        *,
        approval_state: str = APPROVED_FOR_TRAINING,
        annotation_count: int = 1,
    ) -> dict[str, object]:
        return {
            "stable_image_id": content_record_key(path),
            "normalized_rel_path": path,
            "current_raw_identity": raw_identity,
            "adopted_identity": raw_identity,
            "approved_identity": raw_identity,
            "state": "approved",
            "eligible": True,
            "annotation_count": annotation_count,
            "class_map_digest": class_map_digest(["crack"]),
            "approval_state": approval_state,
        }

    def inventory(self, rows, labels=("crack",)) -> InventoryBuild:
        return InventoryBuild(
            dataset_binding="e" * 64,
            inventory_token=self.token,
            class_labels=tuple(labels),
            items=tuple(rows),
            summary={},
            operation_counts={},
        )

    def create(self, rows, ids, *, labels=("crack",), created_at="2026-10-04T00:00:00+00:00"):
        inventory = self.inventory(rows, labels)
        with patch.object(
            snapshot_spec,
            "build_inventory_with",
            side_effect=lambda _session, finalize: finalize(inventory),
        ):
            return create_snapshot_spec(
                object(),
                inventory_token=self.token,
                stable_image_ids=ids,
                created_at=created_at,
            )

    def test_semantic_json_and_digest_golden_fixture(self) -> None:
        spec = self.create(
            [self.row("images/a.png", "a" * 64, annotation_count=2)],
            [content_record_key("images/a.png")],
        )
        payload = snapshot_spec._semantic_payload(
            schema_version=spec.schema_version,
            raw_identity_schema_version=spec.raw_identity_schema_version,
            class_map_digest_value=spec.class_map_digest,
            class_map=spec.class_map,
            members=spec.members,
            summary=spec.summary,
        )
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        expected_canonical = (
            '{"class_map":[{"class_id":0,"label":"crack"}],"class_map_digest":"0cbf4d73d266b15a978ccfacad8f48'
            '55d39e07b2f47130846eb97fd97029f1aa","domain":"trainer_snapshot_spec_v1","members":[{"adopted_ide'
            'ntity":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","annotation_count":2,"'
            'approval_state":"approved_for_training","approved_identity":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
            'aaaaaaaaaaaaaaaaaaaaaaaaaaaaa","class_map_digest":"0cbf4d73d266b15a978ccfacad8f4855d39e07b2f4713'
            '0846eb97fd97029f1aa","current_raw_identity":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
            'aaaaaaaaaaaaa","lifecycle_state":"approved","normalized_rel_path":"images/a.png","stable_image_i'
            'd":"50edaf76ce4dfb9d6b331d4b2544406bd52abb6dcb19058a9724dc61493ac862"}],"raw_identity_schema_ver'
            'sion":1,"schema_version":1,"summary":{"annotation_count_total":2,"class_count":1,"confirmed_empt'
            'y_count":0,"member_count":1}}'
        )
        self.assertEqual(
            canonical,
            expected_canonical,
        )
        self.assertEqual(
            hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "3745f0d80a3a0ce12c4c5834c2b1cb4c97b10d160441d35a07761213d6ecc04a",
        )

    def test_request_order_and_timestamp_do_not_change_digest(self) -> None:
        rows = [
            self.row("images/b.png", "b" * 64),
            self.row("images/a.png", "a" * 64),
        ]
        first = self.create(
            rows,
            [content_record_key("images/a.png"), content_record_key("images/b.png")],
            created_at="2026-10-04T00:00:00+00:00",
        )
        second = self.create(
            rows,
            [content_record_key("images/b.png"), content_record_key("images/a.png")],
            created_at="2027-01-01T00:00:00+00:00",
        )
        self.assertEqual(first.spec_digest, second.spec_digest)
        self.assertEqual(
            [member.normalized_rel_path for member in first.members],
            ["images/a.png", "images/b.png"],
        )
        self.assertNotEqual(first.created_at, second.created_at)

    def test_member_raw_identity_approval_state_and_class_map_change_digest(self) -> None:
        a = self.row("images/a.png", "a" * 64)
        b = self.row("images/b.png", "b" * 64)
        original = self.create([a, b], [a["stable_image_id"]])
        self.assertNotEqual(
            original.spec_digest,
            self.create([a, b], [b["stable_image_id"]]).spec_digest,
        )
        self.assertNotEqual(
            original.spec_digest,
            self.create([self.row("images/a.png", "c" * 64)], [a["stable_image_id"]]).spec_digest,
        )

        empty_row = self.row(
            "images/a.png",
            "d" * 64,
            approval_state=CONFIRMED_EMPTY,
            annotation_count=0,
        )
        empty_spec = self.create([empty_row], [a["stable_image_id"]])
        self.assertNotEqual(original.spec_digest, empty_spec.spec_digest)
        self.assertEqual(empty_spec.members[0].approval_state, CONFIRMED_EMPTY)

        two_class_row = dict(a)
        two_class_row["class_map_digest"] = class_map_digest(["pothole", "crack"])
        two_class_spec = self.create(
            [two_class_row],
            [a["stable_image_id"]],
            labels=("pothole", "crack"),
        )
        self.assertNotEqual(original.spec_digest, two_class_spec.spec_digest)

    def test_confirmed_empty_summary_and_member_are_explicit(self) -> None:
        row = self.row(
            "images/empty.png",
            "e" * 64,
            approval_state=CONFIRMED_EMPTY,
            annotation_count=0,
        )
        spec = self.create([row], [row["stable_image_id"]])
        self.assertEqual(spec.members[0].annotation_count, 0)
        self.assertEqual(spec.members[0].approval_state, CONFIRMED_EMPTY)
        self.assertEqual(spec.summary.member_count, 1)
        self.assertEqual(spec.summary.annotation_count_total, 0)
        self.assertEqual(spec.summary.confirmed_empty_count, 1)

    def test_duplicate_request_ids_are_rejected(self) -> None:
        stable_id = content_record_key("images/a.png")
        with self.assertRaises(SnapshotSpecError) as raised:
            self.create([self.row("images/a.png", "a" * 64)], [stable_id, stable_id])
        self.assertEqual(raised.exception.code, "duplicate_selection")

    def test_duplicate_raw_identities_across_paths_are_rejected(self) -> None:
        rows = [
            self.row("images/a.png", "a" * 64),
            self.row("images/b.png", "a" * 64),
        ]
        with self.assertRaises(SnapshotSpecError) as raised:
            self.create(rows, [row["stable_image_id"] for row in rows])
        self.assertEqual(raised.exception.code, "duplicate_raw_identity")

    def test_unknown_and_ineligible_members_are_rejected_without_partial_spec(self) -> None:
        eligible = self.row("images/a.png", "a" * 64)
        ineligible = dict(self.row("images/b.png", "b" * 64))
        ineligible["eligible"] = False
        ineligible["state"] = "awaiting_approval"
        with self.assertRaises(SnapshotSpecError) as unknown:
            self.create([eligible], ["9" * 64])
        self.assertEqual(unknown.exception.code, "unknown_stable_image_id")
        with self.assertRaises(SnapshotSpecError) as rejected:
            self.create([eligible, ineligible], [eligible["stable_image_id"], ineligible["stable_image_id"]])
        self.assertEqual(rejected.exception.code, "ineligible_selection")

    def test_validation_rejects_absolute_paths_and_identity_mismatch(self) -> None:
        row = self.row("images/a.png", "a" * 64)
        spec = self.create([row], [row["stable_image_id"]])
        member = spec.members[0]
        with self.assertRaises(SnapshotSpecError):
            validate_snapshot_spec(replace(spec, members=(replace(member, normalized_rel_path="C:/image.png"),)))
        with self.assertRaises(SnapshotSpecError) as mismatch:
            validate_snapshot_spec(replace(spec, members=(replace(member, approved_identity="b" * 64),)))
        self.assertEqual(mismatch.exception.code, "identity_mismatch")

    def test_validation_rejects_class_map_mismatch_noncanonical_order_and_duplicate_path(self) -> None:
        a = self.row("images/a.png", "a" * 64)
        b = self.row("images/b.png", "b" * 64)
        spec = self.create([a, b], [a["stable_image_id"], b["stable_image_id"]])
        with self.assertRaises(SnapshotSpecError) as class_mismatch:
            validate_snapshot_spec(replace(spec, class_map_digest="9" * 64))
        self.assertEqual(class_mismatch.exception.code, "class_map_mismatch")

        with self.assertRaises(SnapshotSpecError) as order_error:
            validate_snapshot_spec(replace(spec, members=tuple(reversed(spec.members))))
        self.assertEqual(order_error.exception.code, "noncanonical_order")

        duplicate_path = replace(spec.members[1], normalized_rel_path=spec.members[0].normalized_rel_path)
        with self.assertRaises(SnapshotSpecError):
            validate_snapshot_spec(replace(spec, members=(spec.members[0], duplicate_path)))

    def test_summary_digest_and_unknown_versions_fail_closed(self) -> None:
        row = self.row("images/a.png", "a" * 64)
        spec = self.create([row], [row["stable_image_id"]])
        with self.assertRaises(SnapshotSpecError) as summary_error:
            validate_snapshot_spec(replace(spec, summary=replace(spec.summary, member_count=2)))
        self.assertEqual(summary_error.exception.code, "invalid_summary")
        with self.assertRaises(SnapshotSpecError) as digest_error:
            validate_snapshot_spec(replace(spec, spec_digest="0" * 64, spec_id="0" * 64))
        self.assertEqual(digest_error.exception.code, "digest_mismatch")
        with self.assertRaises(SnapshotSpecError) as schema_error:
            validate_snapshot_spec(replace(spec, schema_version=SNAPSHOT_SPEC_SCHEMA_VERSION + 1))
        self.assertEqual(schema_error.exception.code, "unknown_schema")
        with self.assertRaises(SnapshotSpecError) as raw_schema_error:
            validate_snapshot_spec(replace(spec, raw_identity_schema_version=RAW_IDENTITY_SCHEMA_VERSION + 1))
        self.assertEqual(raw_schema_error.exception.code, "unknown_raw_identity_schema")

    def valid_spec(self):
        row = self.row("images/a.png", "a" * 64)
        return self.create([row], [row["stable_image_id"]])

    def test_durable_value_roundtrip(self):
        spec = self.valid_spec()
        self.assertEqual(snapshot_spec_from_dict(spec.to_dict()), spec)
        self.assertEqual(snapshot_spec_from_json(snapshot_spec._canonical_json(spec.to_dict())), spec)

    def test_durable_decoder_rejects_extra_fields(self):
        for target in ("root", "member", "class", "summary"):
            value = self.valid_spec().to_dict()
            selected = {"root": value, "member": value["members"][0],
                        "class": value["class_map"][0], "summary": value["summary"]}[target]
            selected["unexpected"] = True
            with self.assertRaises(SnapshotSpecError):
                snapshot_spec_from_dict(value)

    def test_durable_decoder_rejects_type_coercion(self):
        for value in ("1", True, 1.0):
            data = self.valid_spec().to_dict()
            data["members"][0]["annotation_count"] = value
            with self.assertRaises(SnapshotSpecError):
                snapshot_spec_from_dict(data)

    def test_durable_duplicate_json_keys_rejected(self):
        encoded = snapshot_spec._canonical_json(self.valid_spec().to_dict())
        with self.assertRaises(SnapshotSpecError):
            snapshot_spec_from_json(b'{"schema_version":1,' + encoded[1:])

    def test_timezone_aware_timestamp_required(self):
        spec = self.valid_spec()
        for value in ("", "2026-10-05", "2026-10-05T00:00:00", "malformed",
                      "2026-02-30T00:00:00Z", "2026-10-05T00:00:00+25:00", "2026-10-05T00:00:00+04:99"):
            with self.assertRaises(SnapshotSpecError):
                validate_snapshot_spec(replace(spec, created_at=value))

    def test_timezone_string_preserved_and_digest_unchanged(self):
        spec = self.valid_spec()
        for value in ("2026-10-05T00:00:00Z", "2026-10-05T00:00:00.123+04:00"):
            updated = replace(spec, created_at=value)
            self.assertEqual(snapshot_spec_from_dict(updated.to_dict()).created_at, value)
            self.assertEqual(updated.spec_digest, spec.spec_digest)


if __name__ == "__main__":
    unittest.main()

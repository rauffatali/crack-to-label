import unittest
from pathlib import Path
from unittest.mock import patch

from core.trainer.readiness import ReadinessItem, ReadinessReport, SOURCE_DATASET
from gui.web.backend.api import trainer_readiness_dispatch as dispatch


def _report() -> ReadinessReport:
    items = tuple(
        ReadinessItem(
            image_id=index,
            stable_id=f"image-{index}",
            rel_path=f"images/{index}.png",
            source_domain=SOURCE_DATASET,
            state="selectable",
            eligible=True,
            selectable=True,
            approval_state=None,
            annotation_count=1,
            class_count=0,
            representations=("masks",),
            confirmed_empty=False,
            can_approve=False,
            can_confirm_empty=False,
            reason_codes=(),
            reasons=(),
        )
        for index in range(4)
    )
    return ReadinessReport(
        schema_version=2,
        dataset_loaded=True,
        annotation_source=SOURCE_DATASET,
        class_map_digest="digest",
        total_images=4,
        candidate_images=4,
        annotated_images=4,
        approved_images=0,
        eligible_images=4,
        warning_images=0,
        stale_approval_images=0,
        confirmed_empty_images=0,
        ineligible_images=0,
        representation_counts={"boxes": 0, "polygons": 0, "masks": 4, "confirmed_empty": 0},
        ordering={"key": "normalized_relative_path", "direction": "ascending", "version": 1},
        page=1,
        page_size=4,
        total_pages=1,
        items=items,
    )


class SourceReadinessCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        with dispatch._CACHE_LOCK:
            dispatch._CACHE.clear()

    def test_reuses_recent_source_scan_for_paging_and_selection(self) -> None:
        report = _report()
        context = (Path("C:/dataset"), [f"images/{index}.png" for index in range(4)], ["target"])
        with patch.object(dispatch, "_source_context", return_value=context), patch.object(
            dispatch, "build_readiness_report", return_value=report
        ) as builder:
            first = dispatch._paged_source_response(1, 2)
            selection = dispatch.trainer_readiness_selection(
                annotation_source=SOURCE_DATASET,
                mode="first_n",
                count=2,
            )

        self.assertEqual(builder.call_count, 1)
        self.assertEqual([item.stable_id for item in first.items], ["image-0", "image-1"])
        self.assertEqual(selection.stable_ids, ["image-0", "image-1"])

    def test_context_change_forces_a_new_scan(self) -> None:
        report = _report()
        contexts = [
            (Path("C:/dataset"), ["images/0.png"], ["target"]),
            (Path("C:/dataset"), ["images/0.png", "images/1.png"], ["target"]),
        ]
        with patch.object(dispatch, "_source_context", side_effect=contexts), patch.object(
            dispatch, "build_readiness_report", return_value=report
        ) as builder:
            dispatch._full_source_report()
            dispatch._full_source_report()

        self.assertEqual(builder.call_count, 2)


if __name__ == "__main__":
    unittest.main()

"""Regression coverage for Sync export → Trainer app-output discovery."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from core.io.utils import resolve_dataset_export_dir
from core.trainer.planning import DERIVED_FROM_POLYGON
from core.trainer.readiness import (
    APP_OUTPUT,
    APPROVED_FOR_TRAINING,
    SOURCE_DATASET,
    build_readiness_report,
    content_record_path,
    load_content_record,
    set_approval,
    write_content_record,
)
from core.trainer.snapshot_materialization import _load_geometry
from core.state.app import ImageAnnotation
from gui.web.backend.api import (
    dataset as dataset_api,
    dataset_load_dispatch,
    export as export_api,
    trainer,
    trainer_readiness_dispatch,
)
from gui.web.backend.schemas import DatasetLoadRequest
from gui.web.backend.services.trainer_output_registration import (
    install_export_training_registration,
    reconcile_existing_app_outputs_for_training,
    register_synced_yolo_outputs_for_training,
)
from gui.web.backend.session import get_session


class ExportTrainerHandoffTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="ctl-export-trainer-")
        self.dataset = Path(self.temp.name) / "dataset"
        image_dir = self.dataset / "images"
        image_dir.mkdir(parents=True)
        self.rel_path = "images/crack-01.png"
        Image.new("RGB", (100, 80), (30, 40, 50)).save(
            self.dataset / self.rel_path
        )
        self.labels = ["crack"]
        self.session = get_session()
        self.session.reset()

    def tearDown(self) -> None:
        self.session.reset()
        self.temp.cleanup()

    def write_synced_segmentation(self) -> Path:
        output_root = Path(
            resolve_dataset_export_dir(
                str(self.dataset),
                self.rel_path,
                "output",
                use_split_dirs=True,
            )
        )
        yolo_dir = output_root / "mask" / "yolo"
        yolo_dir.mkdir(parents=True, exist_ok=True)
        path = yolo_dir / "crack-01.txt"
        path.write_text(
            "0 0.10 0.10 0.80 0.10 0.80 0.80 0.10 0.80\n",
            encoding="utf-8",
        )
        return path

    def attach_dataset_session(self) -> None:
        # Trainer selection only needs the loaded dataset identity, ordered image
        # membership and class map.  Keep this regression independent from the
        # annotation controller so it tests the actual selection endpoint logic.
        self.session.dataset_path = self.dataset
        self.session.images = [self.rel_path]
        self.session.labels = list(self.labels)
        self.session.app_state = object()

    def test_trainer_discovers_preexisting_output_without_trainer_metadata(self) -> None:
        """Loading a dataset with legacy /output must populate Saved App Output."""
        self.write_synced_segmentation()
        self.assertFalse(content_record_path(self.dataset, self.rel_path).exists())

        loaded = dataset_load_dispatch.load_dataset(
            DatasetLoadRequest(
                path=str(self.dataset),
                skip_validation=True,
                labels=self.labels,
                reset_annotations=True,
            )
        )
        self.assertTrue(loaded.success)

        response = trainer_readiness_dispatch.trainer_readiness(
            annotation_source=APP_OUTPUT,
            page=1,
            page_size=20,
        )

        self.assertTrue(content_record_path(self.dataset, self.rel_path).is_file())
        self.assertEqual(response.candidate_images, 1)
        self.assertEqual(len(response.items), 1)
        item = response.items[0]
        self.assertEqual(item.source_domain, APP_OUTPUT)
        self.assertTrue(item.can_approve)
        self.assertFalse(item.selectable)
        self.assertIsNone(item.approval_state)
        self.assertIn("polygons", item.representations)

        # Discovery is not approval.  Only the existing explicit approval step
        # makes the candidate selectable.
        set_approval(
            self.dataset,
            self.rel_path,
            state=APPROVED_FOR_TRAINING,
            class_labels=self.labels,
            reviewer="regression-test",
        )
        selection = trainer_readiness_dispatch.trainer_readiness_selection(
            annotation_source=APP_OUTPUT,
            mode="all",
            count=None,
        )
        self.assertEqual(selection.available_selectable, 1)
        self.assertEqual(list(selection.stable_ids), [item.stable_id])

        # App output must remain separate from source-dataset provenance.
        source_report = build_readiness_report(
            self.dataset,
            [self.rel_path],
            self.labels,
            annotation_source=SOURCE_DATASET,
            page_size=20,
        )
        self.assertEqual(source_report.candidate_images, 0)

    def test_preexisting_output_reconciliation_preserves_saved_empty_record(self) -> None:
        """File fallback must never resurrect annotations over canonical Save state."""
        self.write_synced_segmentation()
        write_content_record(
            self.dataset,
            self.rel_path,
            ImageAnnotation(),
            self.labels,
        )

        registered = reconcile_existing_app_outputs_for_training(
            dataset_path=str(self.dataset),
            image_files=[self.rel_path],
            class_labels=self.labels,
        )

        self.assertEqual(registered, 0)
        record = load_content_record(self.dataset, self.rel_path)
        self.assertIsNotNone(record)
        self.assertEqual(int(record.get("annotation_count", -1)), 0)

    def test_synced_yolo_seg_becomes_approvable_then_selectable_app_output_only(self) -> None:
        self.write_synced_segmentation()

        registered = register_synced_yolo_outputs_for_training(
            dataset_path=str(self.dataset),
            image_files=[self.rel_path],
            class_labels=self.labels,
            include_bbox=False,
            include_segmentation=True,
        )

        self.assertEqual(registered, 1)
        self.assertTrue(content_record_path(self.dataset, self.rel_path).is_file())

        app_report = build_readiness_report(
            self.dataset,
            [self.rel_path],
            self.labels,
            annotation_source=APP_OUTPUT,
            page_size=20,
        )
        self.assertEqual(app_report.candidate_images, 1)
        self.assertEqual(len(app_report.items), 1)
        item = app_report.items[0]
        self.assertEqual(item.source_domain, APP_OUTPUT)
        # Registration makes the export review-ready, not training-approved.
        # The existing explicit approval gate therefore keeps it ineligible and
        # unselectable until a human approves the current content digest.
        self.assertFalse(item.eligible)
        self.assertTrue(item.can_approve)
        self.assertFalse(item.selectable)
        self.assertIn("polygons", item.representations)

        # Generated app output must never leak into source-dataset provenance.
        source_report = build_readiness_report(
            self.dataset,
            [self.rel_path],
            self.labels,
            annotation_source=SOURCE_DATASET,
            page_size=20,
        )
        self.assertEqual(source_report.candidate_images, 0)

        self.attach_dataset_session()
        before_approval = trainer.trainer_readiness_selection(
            annotation_source=APP_OUTPUT,
            mode="all",
            count=None,
        )
        self.assertEqual(before_approval.available_selectable, 0)
        self.assertEqual(list(before_approval.stable_ids), [])

        set_approval(
            self.dataset,
            self.rel_path,
            state=APPROVED_FOR_TRAINING,
            class_labels=self.labels,
            reviewer="regression-test",
        )
        approved_report = build_readiness_report(
            self.dataset,
            [self.rel_path],
            self.labels,
            annotation_source=APP_OUTPUT,
            page_size=20,
        )
        approved = approved_report.items[0]
        self.assertTrue(approved.selectable)
        self.assertEqual(approved.approval_state, APPROVED_FOR_TRAINING)

        selection = trainer.trainer_readiness_selection(
            annotation_source=APP_OUTPUT,
            mode="all",
            count=None,
        )
        self.assertEqual(selection.available_selectable, 1)
        self.assertEqual(list(selection.stable_ids), [approved.stable_id])

        # Snapshot materialization must consume the exact generated app-output
        # YOLO segmentation rather than falling back to source-dataset files.
        geometry, labels, source_format, source_digest = _load_geometry(
            dataset_root=self.dataset,
            rel_path=self.rel_path,
            annotation_source=APP_OUTPUT,
            provenance=DERIVED_FROM_POLYGON,
            class_labels=self.labels,
            width=100,
            height=80,
        )
        self.assertEqual(source_format, "YOLO_SEG")
        self.assertEqual(labels, ["crack"])
        self.assertEqual(len(geometry), 1)
        for actual, expected in zip(geometry[0], [10.0, 8.0, 80.0, 64.0]):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertTrue(str(source_digest).startswith("sha256:"))

    def test_dataset_info_counts_canonical_trainer_app_output_without_file_discovery(self) -> None:
        annotation = ImageAnnotation(
            polygons=[[(10, 10), (80, 10), (80, 70), (10, 70)]],
            polygon_labels=["crack"],
            polygon_needs_review=[False],
            polygon_review_status=["reviewed"],
        )
        write_content_record(
            self.dataset,
            self.rel_path,
            annotation,
            self.labels,
        )
        self.attach_dataset_session()

        # Reproduce the UI/Trainer inconsistency directly: Trainer can see the
        # canonical record even when legacy generated-file discovery yields
        # nothing. The sidebar must still count the same App Output candidate.
        with patch.object(
            dataset_api,
            "find_output_annotation_files",
            return_value={},
        ):
            info = dataset_api.dataset_info()

        stats = info["stats"]
        self.assertIsNotNone(stats)
        self.assertEqual(stats["app_annotated_images"], 1)
        self.assertEqual(stats["app_progress"]["processed_images"], 1)
        self.assertEqual(stats["app_progress"]["progress_percent"], 100.0)

        report = build_readiness_report(
            self.dataset,
            [self.rel_path],
            self.labels,
            annotation_source=APP_OUTPUT,
            page_size=20,
        )
        self.assertEqual(report.candidate_images, 1)

    def test_dataset_info_reports_current_app_output_after_sync(self) -> None:
        self.write_synced_segmentation()
        self.attach_dataset_session()

        info = dataset_api.dataset_info()
        stats = info["stats"]

        self.assertIsNotNone(stats)
        self.assertEqual(stats["app_annotated_images"], 1)
        self.assertTrue(stats["has_app_output"])
        self.assertEqual(stats["app_progress"]["processed_images"], 1)
        self.assertEqual(stats["app_progress"]["remaining_images"], 0)
        self.assertEqual(stats["app_progress"]["progress_percent"], 100.0)

    def test_saved_empty_app_output_overrides_source_during_sync(self) -> None:
        empty = ImageAnnotation()
        abs_path = str(self.dataset / self.rel_path)
        session = SimpleNamespace(
            app_state=SimpleNamespace(annotations={abs_path: empty}),
            controller=SimpleNamespace(non_empty_annotations=lambda: {}),
        )

        self.assertEqual(
            export_api._collect_export_overrides(
                session,
                str(self.dataset),
                [self.rel_path],
            ),
            {},
        )

        non_empty = ImageAnnotation(
            polygons=[[(10, 10), (80, 10), (80, 70), (10, 70)]],
            polygon_labels=["crack"],
            polygon_needs_review=[False],
            polygon_review_status=["reviewed"],
        )
        write_content_record(
            self.dataset,
            self.rel_path,
            non_empty,
            self.labels,
        )
        # A content record created by a non-empty save/Sync must not let a stale
        # empty AppState cache suppress that non-empty content.
        self.assertEqual(
            export_api._collect_export_overrides(
                session,
                str(self.dataset),
                [self.rel_path],
            ),
            {},
        )

        write_content_record(
            self.dataset,
            self.rel_path,
            empty,
            self.labels,
        )
        overrides = export_api._collect_export_overrides(
            session,
            str(self.dataset),
            [self.rel_path],
        )

        self.assertEqual(list(overrides), [abs_path])
        self.assertIs(overrides[abs_path], empty)

    def test_web_sync_wrapper_registers_successful_yolo_seg_output(self) -> None:
        self.write_synced_segmentation()
        calls: list[dict] = []

        def fake_sync_dataset_exports(**kwargs):
            calls.append(dict(kwargs))
            return [("yolo_seg", True, None)]

        module = SimpleNamespace(sync_dataset_exports=fake_sync_dataset_exports)
        install_export_training_registration(module)

        results = module.sync_dataset_exports(
            dataset_path=str(self.dataset),
            image_files=[self.rel_path],
            class_labels=self.labels,
            export_yolo_bbox=False,
            export_yolo_seg=True,
        )

        self.assertEqual(results, [("yolo_seg", True, None)])
        self.assertEqual(len(calls), 1)
        self.assertTrue(content_record_path(self.dataset, self.rel_path).is_file())

        self.attach_dataset_session()
        report = trainer_readiness_dispatch.trainer_readiness(
            annotation_source=APP_OUTPUT,
            page=1,
            page_size=20,
        )
        self.assertEqual(report.candidate_images, 1)
        self.assertTrue(report.items[0].can_approve)
        self.assertFalse(report.items[0].selectable)

    def test_web_sync_wrapper_does_not_register_after_export_failure(self) -> None:
        self.write_synced_segmentation()

        def fake_sync_dataset_exports(**_kwargs):
            return [("yolo_seg", False, RuntimeError("synthetic export failure"))]

        module = SimpleNamespace(sync_dataset_exports=fake_sync_dataset_exports)
        install_export_training_registration(module)
        results = module.sync_dataset_exports(
            dataset_path=str(self.dataset),
            image_files=[self.rel_path],
            class_labels=self.labels,
            export_yolo_bbox=False,
            export_yolo_seg=True,
        )

        self.assertFalse(results[0][1])
        self.assertFalse(content_record_path(self.dataset, self.rel_path).exists())

    def test_web_sync_wrapper_surfaces_registration_failure(self) -> None:
        def fake_sync_dataset_exports(**_kwargs):
            return [("yolo_seg", True, None)]

        module = SimpleNamespace(sync_dataset_exports=fake_sync_dataset_exports)
        install_export_training_registration(module)

        with patch(
            "gui.web.backend.services.trainer_output_registration."
            "register_synced_yolo_outputs_for_training",
            side_effect=RuntimeError("synthetic registration failure"),
        ):
            results = module.sync_dataset_exports(
                dataset_path=str(self.dataset),
                image_files=[self.rel_path],
                class_labels=self.labels,
                export_yolo_bbox=False,
                export_yolo_seg=True,
            )

        self.assertEqual(results[0], ("yolo_seg", True, None))
        self.assertEqual(results[-1][0], "trainer_app_output_registration")
        self.assertFalse(results[-1][1])
        self.assertIsInstance(results[-1][2], RuntimeError)

    def test_web_sync_wrapper_ignores_non_yolo_exports(self) -> None:
        calls: list[dict] = []

        def fake_sync_dataset_exports(**kwargs):
            calls.append(dict(kwargs))
            return [("coco", True, None)]

        module = SimpleNamespace(sync_dataset_exports=fake_sync_dataset_exports)
        install_export_training_registration(module)
        # Installing twice must stay idempotent and must not stack wrappers.
        install_export_training_registration(module)

        results = module.sync_dataset_exports(
            dataset_path=str(self.dataset),
            image_files=[self.rel_path],
            class_labels=self.labels,
            export_yolo_bbox=False,
            export_yolo_seg=False,
            export_coco=True,
        )

        self.assertEqual(results, [("coco", True, None)])
        self.assertEqual(len(calls), 1)
        self.assertFalse(content_record_path(self.dataset, self.rel_path).exists())

    def test_main_installs_export_training_registration(self) -> None:
        # Production wiring matters: helper-level tests alone would not catch a
        # missing installation call in the FastAPI entry point.
        from gui.web.backend import main
        from gui.web.backend.api import export as export_api

        self.assertIsNotNone(main.app)
        self.assertTrue(
            bool(
                getattr(
                    export_api.sync_dataset_exports,
                    "_trainer_registration_installed",
                    False,
                )
            )
        )

    def test_reexport_changes_content_digest_and_stales_old_approval(self) -> None:
        yolo_path = self.write_synced_segmentation()
        register_synced_yolo_outputs_for_training(
            dataset_path=str(self.dataset),
            image_files=[self.rel_path],
            class_labels=self.labels,
            include_bbox=False,
            include_segmentation=True,
        )
        set_approval(
            self.dataset,
            self.rel_path,
            state=APPROVED_FOR_TRAINING,
            class_labels=self.labels,
            reviewer="regression-test",
        )

        yolo_path.write_text(
            "0 0.20 0.20 0.70 0.20 0.70 0.70 0.20 0.70\n",
            encoding="utf-8",
        )
        register_synced_yolo_outputs_for_training(
            dataset_path=str(self.dataset),
            image_files=[self.rel_path],
            class_labels=self.labels,
            include_bbox=False,
            include_segmentation=True,
        )

        report = build_readiness_report(
            self.dataset,
            [self.rel_path],
            self.labels,
            annotation_source=APP_OUTPUT,
            page_size=20,
        )
        item = report.items[0]
        self.assertFalse(item.selectable)
        self.assertEqual(report.stale_approval_images, 1)


if __name__ == "__main__":
    unittest.main()

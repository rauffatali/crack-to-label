from dataclasses import replace
from unittest import TestCase

from core.trainer.model_capabilities import Capability, Contribution, Review, require_operation, review_admissible
from models.ultralytics.train.model_support import enumerate_ultralytics_model_targets


class CapabilityTests(TestCase):
    def setUp(self):
        self.student = Capability("future", "a"*64, "detect", "object_detection", ("crack", "patch"),
                                  "b"*64, "c"*64, 42, "cpu-v1", "d"*64, "adapt", "e"*64, "f"*64, "safe-v1")
        self.mask = replace(self.student, provider="prompt", architecture="f"*64, head="mask",
                            task="prompt_mask", classes=(), operation="propose")
        self.proposal = Contribution(self.mask, "1"*64, "2"*64, "crack")
        self.review = Review(self.student, self.student.classes, "approved", (self.proposal,), "3"*64)

    def test_exact_execution_binding(self):
        cap = self.student
        require_operation(cap, cap.commitment, "adapt")
        for field, value in (("architecture", "2"*64), ("head", "mask"), ("classes", ("patch", "crack")),
                             ("task", "instance_segmentation"), ("version", "4"*64), ("size", 43),
                             ("runtime", "6"*64), ("profile", "other"), ("trust", "7"*64),
                             ("operation", "evaluate"), ("provider", "other"), ("scope", "2"*64), ("container", "object"), ("digest", "8"*64)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                require_operation(replace(cap, **{field:value}), cap.commitment, "adapt")
        for op in ("evaluate", "catalog", "propose", "unknown", "scratch"):
            with self.assertRaises(ValueError):
                require_operation(cap, cap.commitment, op)

    def test_native_parent_and_evaluator_must_keep_class_order(self):
        from core.trainer.class_map_identity import class_map_digest
        from models.ultralytics.train.worker import verify_checkpoint_classes
        labels = ["crack", "patch"]
        digest = class_map_digest(labels)
        verify_checkpoint_classes({0:"crack", 1:"patch"}, labels, digest)
        for actual in ({0:"patch", 1:"crack"}, {0:"crack"}, {False:"crack", 1:"patch"}):
            with self.assertRaises(ValueError):
                verify_checkpoint_classes(actual, labels, digest)
        with self.assertRaises(ValueError):
            verify_checkpoint_classes(dict(enumerate(labels)), labels, "f"*64)

    def test_family_matrix_requires_qualified_receipt(self):
        models = enumerate_ultralytics_model_targets()
        self.assertEqual(len(models), 30)
        for model in models:
            candidate = replace(self.student, provider=model.provider_id, architecture=model.model_digest,
                                head=model.architecture_head)
            with self.assertRaises(ValueError):
                require_operation(candidate, None, "adapt")

    def test_mixed_contributors_and_complete_review(self):
        second = replace(self.proposal, source=replace(self.student, operation="propose"), proposal="4"*64)
        review = replace(self.review, contributions=(self.proposal, second))
        self.assertTrue(review_admissible(review, review.commitment))
        empty = replace(review, contributions=(), state="reviewed_empty")
        self.assertTrue(review_admissible(empty, empty.commitment))
        for bad in (replace(empty, state="approved"), replace(review, state="reviewed_empty"),
                    replace(review, checked=("crack",)), replace(review, state="partial"),
                    replace(review, contributions=(replace(second, target="absent"),)),
                    replace(review, contributions=(replace(second, source=self.student),))):
            self.assertFalse(review_admissible(bad, bad.commitment))
        self.assertFalse(review_admissible(review, empty.commitment))

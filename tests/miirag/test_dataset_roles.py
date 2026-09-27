from pathlib import Path
import tempfile
import unittest

from core.miirag.dataset_roles import (
    DatasetRole,
    assert_no_evaluation_leakage,
    canonical_dataset_id,
    evaluation_leakage,
    make_assignment,
)


class DatasetRoleTests(unittest.TestCase):
    def test_dataset_id_is_stable_for_same_resolved_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(canonical_dataset_id(root), canonical_dataset_id(root / "."))

    def test_feedback_cannot_overlap_frozen_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evaluation = make_assignment(
                tmp,
                DatasetRole.FROZEN_EVALUATION,
                ["images/001.jpg", "images/002.jpg"],
            )
            feedback = make_assignment(
                tmp,
                DatasetRole.HUMAN_FEEDBACK,
                ["images/002.jpg", "images/003.jpg"],
            )
            reasons = evaluation_leakage(feedback, [evaluation])
            self.assertEqual(len(reasons), 1)
            self.assertIn("1 image(s) are reserved for frozen evaluation", reasons[0])
            with self.assertRaisesRegex(ValueError, "Evaluation leakage blocked"):
                assert_no_evaluation_leakage(feedback, [evaluation])

    def test_validation_overlap_is_not_treated_as_training_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evaluation = make_assignment(tmp, DatasetRole.FROZEN_EVALUATION, ["images/001.jpg"])
            validation = make_assignment(tmp, DatasetRole.BASELINE_VALIDATION, ["images/001.jpg"])
            self.assertEqual(evaluation_leakage(validation, [evaluation]), [])

    def test_different_dataset_ids_do_not_false_positive_on_same_relative_name(self) -> None:
        with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right:
            evaluation = make_assignment(left, DatasetRole.FROZEN_EVALUATION, ["images/001.jpg"])
            feedback = make_assignment(right, DatasetRole.HUMAN_FEEDBACK, ["images/001.jpg"])
            self.assertEqual(evaluation_leakage(feedback, [evaluation]), [])


if __name__ == "__main__":
    unittest.main()

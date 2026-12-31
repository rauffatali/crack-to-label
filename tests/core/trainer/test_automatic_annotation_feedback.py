from core.trainer.annotation_feedback import FeedbackShape, infer_outcomes
import unittest


def box(coords, label="crack"):
    return FeedbackShape(kind="box", geometry=coords, label=label)


class AutomaticClassificationTests(unittest.TestCase):
    def test_removed_proposal_overlapping_retained_geometry_is_unresolved(self):
        prediction = box([1, 1, 10, 10])
        retained = box([0, 0, 20, 20])
        for before in ({"retained": retained}, {}):
            with self.subTest(before=before):
                result = infer_outcomes(
                    {"removed": prediction}, before, {"retained": retained},
                    set(), ["crack"], "box", True,
                )
                self.assertEqual([(key, decision.outcome) for key, _, decision in result],
                                 [("removed", "unresolved")])

    def test_disjoint_rejection_and_same_class_miss_are_distinct(self):
        result = infer_outcomes(
            {"removed": box([1, 1, 10, 10])}, {}, {"added": box([50, 50, 60, 60])},
            {"added"}, ["crack"], "box", True,
        )
        self.assertEqual({key: decision.outcome for key, _, decision in result},
                         {"removed": "rejected", None: "missed_instance"})

    def test_overlapping_manual_additions_cannot_count_as_two_misses(self):
        result = infer_outcomes(
            {}, {}, {"a": box([1, 1, 10, 10]), "b": box([2, 1, 11, 10])},
            {"a", "b"}, ["crack"], "box", True,
        )
        self.assertTrue(result)
        self.assertTrue(all(decision.outcome == "unresolved" for _, _, decision in result))

    def test_mixed_outcomes_bind_retained_editor_identity(self):
        originals = {
            "kept": box([1, 1, 10, 10]),
            "edited": box([15, 1, 25, 10]),
            "replaced": box([30, 1, 40, 10]),
            "removed": box([55, 5, 65, 15]),
        }
        before = {"human": box([72, 2, 79, 8], "patch")}
        final = {
            "human": before["human"],
            "new": box([31, 1, 42, 10]),
            "edited": box([15, 1, 25, 10], "patch"),
            "kept": originals["kept"],
        }
        results = infer_outcomes(originals, before, final, {"new"}, ["crack", "patch"], "box", True)
        self.assertEqual({proposal: decision.outcome for proposal, _, decision in results}, {
            "kept": "accepted", "edited": "corrected", "replaced": "redrawn", "removed": "rejected",
        })

    def test_zero_prediction_records_only_new_manual_shape(self):
        original = box([1, 1, 10, 10])
        before = {"existing": original}
        final = {"existing": box([1, 1, 9, 9]), "added": box([20, 20, 30, 30]), "copy": original}
        results = infer_outcomes({}, before, final, {"existing", "added", "copy"}, ["crack"], "box", True)
        self.assertEqual([(proposal, target, decision.outcome) for proposal, target, decision in results],
                         [(None, "added", "missed_instance")])
        self.assertEqual(infer_outcomes({}, before, final, {"added"}, ["crack"], "box", False), [])

    def test_ambiguous_replacements_produce_no_definitive_feedback(self):
        originals = {"a": box([1, 1, 10, 10]), "b": box([2, 2, 11, 11])}
        final = {"new": box([1, 1, 11, 11])}
        result = infer_outcomes(originals, {}, final, {"new"}, ["crack"], "box", True)
        self.assertEqual({key: decision.outcome for key, _, decision in result},
                         {"a": "unresolved", "b": "unresolved"})

    def test_repeat_detection_cannot_recredit_exact_preexisting_geometry(self):
        geometry = box([1, 1, 10, 10])
        self.assertEqual(infer_outcomes(
            {"repeat": geometry}, {"earlier": geometry}, {"repeat": geometry, "earlier": geometry},
            set(), ["crack"], "box", True,
        ), [])
        self.assertEqual(infer_outcomes(
            {"first": geometry, "second": geometry}, {}, {"first": geometry, "second": geometry},
            set(), ["crack"], "box", True,
        ), [])

    def test_polygon_ring_reordering_is_accepted(self):
        ring = [[1, 1], [10, 1], [10, 10], [1, 10]]
        original = FeedbackShape(kind="polygon", label="patch", geometry=ring)
        reordered = original.model_copy(update={"geometry": list(reversed(ring[1:] + ring[:1]))})
        outcomes = infer_outcomes({"a": original}, {}, {"a": reordered}, set(), ["patch"], "polygon", True)
        self.assertEqual(outcomes[0][2].outcome, "accepted")

from dataclasses import replace
from unittest import TestCase

from core.trainer.model_exposure import Member, Reservation, Exposure, genesis
from core.trainer.target_assessment import Origin, Evaluation, Assessment, assess_target


def h(i):
    return f"{i:064x}"


class AssessmentTests(TestCase):
    def setUp(self):
        self.target = Member(h(1), h(2), h(3), h(4), h(5))
        self.other = Member(h(1), h(12), h(13), h(14), h(15))
        self.reserve = Reservation(h(6), 1, "target_operational", (self.target,))
        self.root = Origin("imported", h(1), h(20), h(21), 40, "unknown", (), None)
        self.child = Origin("registered", h(1), h(22), h(23), 41, "verified", (self.other,), self.root.key)
        self.first = Evaluation(h(24), h(25), self.root.key, self.reserve.key, h(26), h(27), h(28),
                                (("box.map50", .25),))
        self.second = replace(self.first, receipt=h(29), model=self.child.key, scores=(("box.map50", .5),))
        self.event = Exposure(h(30), 1, genesis(h(30)), self.root.key, "operational_reserve",
                              self.reserve.members, self.reserve.key)
        self.pair = Assessment((self.root,), (self.child, self.root), self.first, self.second,
                               self.reserve, h(30), self.event.seal, h(32), h(33), h(34), h(35),
                               (("box.map50", "maximize", .1, True),), None)

    def evaluate(self, pair, events=None, trusted=None):
        return assess_target(pair, events or (self.event,), trusted if trusted is not None else pair.commitment)

    def test_imported_target_requires_independent_binding(self):
        pair = self.pair
        result = self.evaluate(pair)
        self.assertTrue(result["limited"])
        self.assertEqual(result["upstream"], ["unknown","verified"])
        self.assertEqual(result["retention"], "unknown")
        self.assertFalse(result["adopted"] or result["activated"])
        self.assertEqual(result["anchor"], self.root.key)
        self.assertEqual(result["parent"], self.root.key)
        self.assertFalse(assess_target(pair, (self.event,), None)["limited"])
        for attr in ("policy", "acquisition", "review", "declaration"):
            bad = replace(pair, **{attr:h(90)})
            self.assertFalse(self.evaluate(bad, trusted=pair.commitment)["limited"])
        for attr in ("annotation", "transform", "settings", "population", "reservation"):
            bad = replace(pair, right=replace(self.second, **{attr:h(99)}))
            self.assertFalse(self.evaluate(bad)["limited"])
        self.assertFalse(self.evaluate(replace(pair, right=replace(self.second, scores=(("box.map50", .1),))))["limited"])

    def test_unrelated_anchor_or_missing_local_history_never_authorizes(self):
        other = replace(self.root, version=h(80), digest=h(81))
        child = replace(self.child, parent=other.key)
        pair = replace(self.pair, candidate=(child,other), right=replace(self.second, model=child.key))
        self.assertIn("anchor_mismatch", self.evaluate(pair)["conflicts"])
        self.assertFalse(self.evaluate(pair)["limited"])
        partial = replace(self.child, membership="partial")
        pair = replace(self.pair, candidate=(partial,self.root), right=replace(self.second, model=partial.key))
        self.assertIn("local_membership_unverified", self.evaluate(pair)["conflicts"])
        self.assertFalse(self.evaluate(pair)["limited"])

    def test_reservation_must_precede_reuse(self):
        selection = replace(self.event, purpose="selection", model=self.child.key)
        no_reservation = replace(self.pair, head=selection.seal, reuse_permission=h(78))
        self.assertIn("reservation_missing", self.evaluate(no_reservation, (selection,))["conflicts"])
        self.assertFalse(self.evaluate(no_reservation, (selection,))["limited"])
        late = replace(self.event, sequence=2, previous=selection.seal)
        late_pair = replace(no_reservation, head=late.seal)
        self.assertIn("reservation_not_prior", self.evaluate(late_pair,(selection,late))["conflicts"])
        self.assertFalse(self.evaluate(late_pair,(selection,late))["limited"])
        selection = replace(selection, sequence=2, previous=self.event.seal)
        authorized = replace(self.pair, head=selection.seal, reuse_permission=h(78))
        self.assertTrue(self.evaluate(authorized,(self.event,selection))["limited"])

    def test_optional_only_and_duplicate_policy_cannot_authorize(self):
        optional = ("box.map50", "maximize", .1, False)
        for rules in ((optional,), self.pair.rules + (optional,)):
            with self.assertRaises(ValueError):
                replace(self.pair, rules=rules)

    def test_overlap_on_either_side_and_same_bytes(self):
        root = replace(self.root, membership="partial", exposure=(replace(self.other, raw=self.target.derived),))
        child = replace(self.child, parent=root.key)
        for pair in (replace(self.pair, baseline=(root,), left=replace(self.first, model=root.key)),
                     replace(self.pair, candidate=(child,root), right=replace(self.second, model=child.key))):
            self.assertIn("weight_exposure", self.evaluate(pair)["conflicts"])
        same = replace(self.child, digest=self.root.digest, size=self.root.size)
        pair = replace(self.pair, candidate=(same,self.root), right=replace(self.second, model=same.key))
        self.assertFalse(self.evaluate(pair)["limited"])

    def test_programme_survives_reanchor(self):
        for purpose in ("train", "tuning", "validation", "selection", "final_reserve"):
            event = replace(self.event, purpose=purpose, model=h(77),
                            reservation=None if purpose in ("train","tuning","validation") else self.reserve.key)
            pair = replace(self.pair, head=event.seal)
            self.assertFalse(self.evaluate(pair, (event,))["limited"])
            allowed = replace(pair, reuse_permission=h(78))
            # Even explicit reuse permission cannot invent a missing reservation.
            self.assertFalse(self.evaluate(allowed, (event,))["limited"])
            self.assertFalse(self.evaluate(allowed, (event,), trusted=pair.commitment)["limited"])
            later = replace(event, sequence=2, previous=self.event.seal)
            reserved = replace(allowed, head=later.seal)
            self.assertEqual(self.evaluate(reserved, (self.event, later))["limited"], purpose == "selection")

    def test_transfer_is_not_a_child(self):
        other = replace(self.root, scope=h(70))
        transfer = replace(self.root, kind="transfer", membership="inherited", parent=other.key)
        pair = replace(self.pair, candidate=(transfer,other), right=replace(self.second, model=transfer.key))
        result = self.evaluate(pair)
        self.assertIsNone(result["parent"])
        self.assertEqual(result["anchor"], other.key)
        self.assertFalse(result["limited"])
        with self.assertRaises(ValueError):
            self.evaluate(replace(pair, candidate=(transfer,self.root)))

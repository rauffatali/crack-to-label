from dataclasses import replace
from unittest import TestCase

from core.trainer.model_exposure import Member, Reservation, Exposure, inspect_history, genesis


class ExposureTests(TestCase):
    def setUp(self):
        self.target = Member("a"*64, "b"*64, "c"*64, "d"*64, "e"*64)
        self.other = Member("1"*64, "2"*64, "3"*64, "4"*64, "5"*64)
        self.reserve = Reservation("6"*64, 1, "target_operational", (self.target,))
        self.programme = "7"*64

    def event(self, purpose, member, reservation=None, prior=None):
        return Exposure(self.programme, 1 if prior is None else 2, genesis(self.programme) if prior is None else prior.seal,
                        "8"*64, purpose, (member,), reservation)

    def test_live_continuation_checks_earlier_weight_origin(self):
        from core.trainer.model_exposure import legacy_origin
        from core.trainer.model_lake import ModelLakeError
        from core.trainer.training_continuation import KIND

        plan = {"initialization": {"kind": KIND, "source_run_id": "a"*32}}
        source = {"plan": plan}
        state = {"scope": self.target.scope, "versions": {}}
        imported = {"initialization": {"kind": "imported_safetensors", "version_id": "f"*64}}
        self.assertFalse(legacy_origin(state, source, lambda _: imported))
        self.assertTrue(legacy_origin(state, source, lambda _: {"initialization": {"kind": "official_catalog"}}))
        with self.assertRaises(ModelLakeError):
            legacy_origin(state, source, lambda _: plan)
        with self.assertRaises(ModelLakeError):
            legacy_origin(state, source, lambda _: {"initialization": {"kind": "registered_parent",
                                                                    "version_id": "d"*64}})

    def test_pre_review_reservation(self):
        raw = replace(self.target, derived=None)
        r = replace(self.reserve, members=(raw,))
        for field in ("raw", "group", "derived"):
            alias = replace(self.other, **{field: raw.raw if field != "group" else raw.group})
            self.assertTrue(r.excludes((alias,)))
        self.assertTrue(r.excludes((replace(self.other, scope=raw.scope, image=raw.image),)))
        self.assertFalse(r.excludes((self.other,)))

    def test_trusted_head_and_missing_history(self):
        e = self.event("train", self.other)
        for events, head in [((), genesis(self.programme)), ((e,), "0"*64), ((e, e), e.seal),
                             ((replace(e, sequence=True),), e.seal)]:
            with self.assertRaises(ValueError):
                inspect_history(self.programme, events, head, self.reserve)

    def test_prior_exposures_and_aliases(self):
        for purpose in ("train", "validation", "tuning", "final", "final_reserve"):
            for alias in (replace(self.other, group=self.target.group), replace(self.other, raw=self.target.derived),
                          replace(self.other, derived=self.target.raw), self.target):
                event = self.event(purpose, alias, "9"*64 if purpose.startswith("final") else None)
                with self.subTest(purpose=purpose, alias=alias):
                    result = inspect_history(self.programme, (event,), event.seal, self.reserve)
                    self.assertIn(purpose, result.conflicts)

    def test_reuse_needs_exact_membership(self):
        for alias in (replace(self.other, group=self.target.group), self.other,
                      replace(self.target, derived=self.other.derived)):
            event = self.event("selection", alias, self.reserve.key)
            self.assertTrue(inspect_history(self.programme, (event,), event.seal, self.reserve).conflicts)
        event = self.event("selection", self.target, self.reserve.key)
        self.assertTrue(inspect_history(self.programme, (event,), event.seal, self.reserve).reused)
        prior = self.event("validation", self.target)
        event = self.event("selection", self.target, self.reserve.key, prior)
        self.assertIn("validation", inspect_history(self.programme, (prior, event), event.seal, self.reserve).conflicts)

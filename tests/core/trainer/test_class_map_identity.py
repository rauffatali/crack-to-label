"""Keep ordered class identity compatible and usable inside strict workers."""
import hashlib
import subprocess
import sys
import unittest
from pathlib import Path

from core.trainer import output_identity


ROOT = Path(__file__).resolve().parents[3]


class ClassMapIdentityTests(unittest.TestCase):
    def test_worker_class_validation_has_no_annotator_import_dependency(self):
        script = """
import importlib.abc
import sys

class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.startswith(("core.io", "core.models", "core.trainer.output_identity"))
                or fullname.split(".")[0] in {"gui", "collector", "torch", "ultralytics",
                                               "numpy", "cv2", "PIL", "fastapi"}):
            raise AssertionError("Unexpected strict-worker dependency: " + fullname)
sys.meta_path.insert(0, Guard())
from models.ultralytics.train import training_class_metrics as metrics
from core.trainer import training_run as domain
labels = ["crack", "joint"]
plan = {"split_plan": {"class_map_digest": "%s"}}
metrics._validate_labels(labels, plan)
try:
    metrics._validate_labels(labels[::-1], plan)
except domain.TrainingRunError as exc:
    assert exc.code == "provider_output_invalid"
else:
    raise AssertionError("Reordered classes must be rejected")
assert not any(n.startswith(("core.io", "core.trainer.output_identity")) for n in sys.modules)
""" % hashlib.sha256(b'{"labels":["crack","joint"]}').hexdigest()
        result = subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_class_identity_preserves_existing_digest_and_validation_contract(self):
        from core.trainer import class_map_identity as shared
        self.assertIs(output_identity.class_map_digest, shared.class_map_digest)
        self.assertIs(output_identity.RawOutputValidationError, shared.RawOutputValidationError)
        for labels, canonical in (
            (["crack", "joint"], '{"labels":["crack","joint"]}'),
            (["joint", "crack"], '{"labels":["joint","crack"]}'),
            (["  craque ", "\u00e9rosion"], '{"labels":["craque","\u00e9rosion"]}'),
            ([42, True], '{"labels":["42","True"]}'),
            ([], '{"labels":[]}'),
        ):
            with self.subTest(labels=labels):
                self.assertEqual(shared.class_map_digest(labels),
                                 hashlib.sha256(canonical.encode("utf-8")).hexdigest())
        for labels in ([""], [" "], [None], [False], [0], ["crack", " crack "]):
            with self.subTest(labels=labels), self.assertRaises(
                    output_identity.RawOutputValidationError) as raised:
                shared.class_map_digest(labels)
            self.assertEqual(raised.exception.code, "invalid_class_map")
            self.assertEqual(str(raised.exception), "The ordered class map is invalid.")
        # The old encoder rejects invalid UTF-8 rather than assigning a digest.
        with self.assertRaises(output_identity.RawOutputValidationError) as raised:
            shared.class_map_digest(["\ud800"])
        self.assertEqual(raised.exception.code, "invalid_annotations")

"""R24: retained framework-native training state, separate from inference weights."""
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

from core.trainer import training_capacity as capacity, training_run as domain, training_runtime, training_workspace
from models.ultralytics.train import model_support
from models.ultralytics.train.staged_output import open_staged_output
from tests.models.ultralytics.train.test_worker_invocation_plan import request_for


class ResumeArtifactTests(unittest.TestCase):
    def test_version_five_accounts_for_retained_state_for_every_local_model(self):
        for model in model_support.enumerate_ultralytics_model_targets():
            base = request_for(model, epochs=1)
            wire = base.to_dict()
            envelope = capacity.production_envelope(wire["model"]["resource_name"])
            roles = {"summary": 16384, "metrics": 524288, "best": envelope.checkpoint,
                     "last": envelope.checkpoint, "resume": envelope.file}
            wire.update(schema_version=3, execution_profile="trusted-local-v1",
                        recipe_profile=capacity.LOCAL_RESEARCH_RECIPE)
            wire["artifact_policy"] = {
                "schema_version": 5, "roles": roles, "aggregate_bytes": sum(roles.values()),
                "max_artifacts": 5, "required_roles": ["last", "metrics", "resume", "summary"],
                "checkpoint_selection": "framework_roles",
                "binding": {"plan_digest": wire["plan"]["plan_digest"],
                            "publication_id": wire["publication_id"], "manifest_sha256": wire["manifest_sha256"],
                            "checkpoint_sha256": wire["plan"]["checkpoint_identity"]["sha256"]},
            }
            wire["producer_staging"] = {"schema_version": 1, "capacity_bytes": envelope.staging + envelope.file,
                                        "inode_limit": capacity.PRODUCTION_STAGING_INODES}
            def budget():
                return capacity.production_budget(training_workspace.ExecutionRequest(
                    domain._canonical(wire), base.inputs))
            with self.subTest(model=wire["model"]["resource_name"]):
                value = budget()
                self.assertEqual(value.staging_bytes, envelope.staging + envelope.file)
                self.assertEqual(value.retained_bytes, sum(roles.values()) + capacity.LOCAL_METADATA_BYTES)
                wire["producer_staging"]["capacity_bytes"] = envelope.staging
                with self.assertRaises(domain.TrainingRunError):
                    budget()
                wire["producer_staging"]["capacity_bytes"] = envelope.staging + envelope.file
                roles["resume"] += 1
                wire["artifact_policy"]["aggregate_bytes"] += 1
                with self.assertRaises(domain.TrainingRunError):
                    budget()
                roles["resume"] -= 1
                wire["artifact_policy"]["aggregate_bytes"] -= 1
                wire["recipe_profile"] = capacity.TRUSTED_RESEARCH_RECIPE
                with self.assertRaises(domain.TrainingRunError):
                    budget()

    def test_resume_bytes_are_distinct_required_and_bound_to_last_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary).resolve()
            weights = stage / "weights"
            weights.mkdir()
            (weights / "last.pt").write_bytes(b"stripped last")
            (weights / "best.pt").write_bytes(b"stripped best")
            (weights / "resume.pt").write_bytes(b"native full state")
            (stage / "args.yaml").write_text("synthetic: true\n")
            (stage / "results.csv").write_text("epoch,train/box_loss\n1,0.5\n2,0.25\n")
            settings = {"imgsz":"96","optimizer":"SGD","nbs":"2","warmup_epochs":"0","close_mosaic":"0"}
            metadata = {"checkpoint_epochs": {"best": 1, "last": 2}, "duration_ms": 100,
                        "optimizer_steps": 2, "settings": settings}
            # The new role is authorized by the exact policy, not by discovering a .pt file.
            limits = {"best": 64, "last": 64, "resume": 64, "metrics": 1024, "summary": 2048}
            def read(roles):
                with training_runtime._pin(stage) as directory, open_staged_output(
                        directory, epochs=2, role_limits=roles, trusted_local=True, task="detect") as output:
                    result = {item.role: os.read(item.fd, 64) for item in output.checkpoints}
                    return result, json.loads(output.summary)
            (stage / "training-result.json").write_bytes(domain._canonical(metadata))
            # Missing epoch provenance is rejected even with a plausible filename.
            with self.assertRaises(domain.TrainingRunError):
                read(limits)
            metadata["resume_epoch"] = 2
            (stage / "training-result.json").write_bytes(domain._canonical(metadata))
            outputs, summary = read(limits)
            self.assertEqual(outputs, {"best": b"stripped best", "last": b"stripped last",
                                       "resume": b"native full state"})
            self.assertEqual(summary["resume_state"], {"format": "ultralytics-native-v1", "epoch": 2})
            with self.assertRaises(domain.TrainingRunError):
                read({role: limit for role, limit in limits.items() if role != "resume"})
            metadata["resume_epoch"] = 1
            (stage / "training-result.json").write_bytes(domain._canonical(metadata))
            with self.assertRaises(domain.TrainingRunError):
                read(limits)
            metadata["resume_epoch"] = 2
            (stage / "training-result.json").write_bytes(domain._canonical(metadata))
            (weights / "resume.pt").unlink()
            with self.assertRaises(domain.TrainingRunError):
                read(limits)

    def test_capture_copies_only_final_unstripped_bytes_and_does_not_overwrite(self):
        from models.ultralytics.train.worker import _retain_resume_checkpoint
        with tempfile.TemporaryDirectory() as temporary:
            # The framework resolves the save path, including Windows 8.3 aliases.
            stage = Path(temporary)
            weights = stage / "framework" / "weights"
            weights.mkdir(parents=True)
            last = weights / "last.pt"
            last.write_bytes(b"native unstripped")
            trainer = SimpleNamespace(last=last.resolve(), epoch=0)
            self.assertIsNone(_retain_resume_checkpoint(trainer, stage, epochs=2, limit=64))
            self.assertFalse((weights / "resume.pt").exists())
            trainer.epoch = 1
            unrelated = stage / "last.pt"
            unrelated.write_bytes(b"foreign checkpoint")
            trainer.last = unrelated.resolve()
            with self.assertRaises(domain.TrainingRunError):
                _retain_resume_checkpoint(trainer, stage, epochs=2, limit=64)
            self.assertFalse((weights / "resume.pt").exists())
            trainer.last = last.resolve()
            self.assertEqual(_retain_resume_checkpoint(trainer, stage, epochs=2, limit=64), 2)
            last.write_bytes(b"stripped final")
            self.assertEqual((weights / "resume.pt").read_bytes(), b"native unstripped")
            with self.assertRaises(domain.TrainingRunError):
                _retain_resume_checkpoint(trainer, stage, epochs=2, limit=64)

    def test_clear_artifacts_keeps_native_state(self):
        from core.trainer.training_workspace_reclamation import _redundant
        self.assertFalse(_redundant("artifacts/resume.pt", preserve_weights=True))
        self.assertFalse(_redundant("artifacts/resume.pt", preserve_weights=False))

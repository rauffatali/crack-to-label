"""Opt-in Windows CPU qualification of sequential composition and replay."""

import json
import os
from pathlib import Path
import sys
from threading import RLock
from types import SimpleNamespace
import unittest
import uuid

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core.storage import ApplicationStorage
from core.trainer import materialization, partition_planning, partition_store
from core.trainer.annotation_feedback import (
    FeedbackDecision, FeedbackJournal, FeedbackShape, Observation, Proposal, file_digest, write_journal, journal_path,
)
from core.trainer.model_lake import ModelLake
from core.trainer.output_inventory import build_inventory
from core.trainer.readiness import AppOutputLifecycle, APPROVED_FOR_TRAINING
from core.trainer.snapshot_spec import create_snapshot_spec
from core.trainer.training_run_store import TrainingRunStore
from gui.web.backend.services import training_submissions
from tests.backend.api import test_trainer_training_submissions as trainer_tests


def concrete_surface(seed, brightness=140, size=256):
    """Generate an independent rough surface and crack for each fixture identity."""
    random = np.random.default_rng(seed)
    grains = np.clip(random.normal(brightness, 16, (size, size)), 0, 255).astype("uint8")
    surface = Image.fromarray(grains).filter(ImageFilter.GaussianBlur(1))
    x = int(random.integers(size // 5, 4 * size // 5))
    vertices = [(x, 0)]
    for y in range(16, size + 16, 16):
        x = max(4, min(size - 5, x + int(random.integers(-13, 14))))
        vertices.append((x, y))
    ImageDraw.Draw(surface).line(vertices, fill=max(0, brightness - 75), width=3)
    return surface.convert("RGB")


@unittest.skipUnless(sys.platform == "win32" and os.environ.get("CTL_QUALIFY_REAL_TRAINING") == "1",
                     "explicit Windows CPU adaptation qualification")
class NativeAdaptation(trainer_tests.ApplicationFixture, unittest.TestCase):
    exercise = trainer_tests.ApplicationNativeAcceptance.exercise

    def source(self, *, index, segment):
        root = self.workspace / f"domain-{index}"
        names = [f"{role}/images/{index}-{i}.png"
                 for i, role in enumerate(("train", "train", "validation", "test"))]
        app = ApplicationStorage.open()
        root.mkdir()
        project = app.register_project(root)
        lifecycle = AppOutputLifecycle(root, ["crack"])
        annotations = {}
        for i, name in enumerate(names):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            image = concrete_surface(index * 20 + i)
            ImageDraw.Draw(image).rectangle((80, 80, 176, 176), outline=(65, 65, 65), width=2)
            image.save(path)
            from core.io.utils import resolve_dataset_export_dir
            output = Path(resolve_dataset_export_dir(str(root), name, "output", use_split_dirs=True))
            bbox = output / "bbox" / "yolo"
            bbox.mkdir(parents=True, exist_ok=True)
            (bbox / (path.stem + ".txt")).write_text("0 0.5 0.5 0.375 0.375\n", encoding="ascii")
            if segment:
                masks = output / "mask" / "yolo"
                masks.mkdir(parents=True, exist_ok=True)
                (masks / (path.stem + ".txt")).write_text(
                    "0 0.3125 0.3125 0.6875 0.3125 0.6875 0.6875 0.3125 0.6875\n", encoding="ascii")
                rows = annotations.setdefault(output, [])
                for kind, geometry in (
                    ("bbox", {"bbox_xyxy": [80, 80, 176, 176]}),
                    ("polygon", {"polygon": [[80, 80], [176, 80], [176, 176], [80, 176]]}),
                ):
                    rows.append({"image_id": name, "annotation_format": kind, "canonical_label": "crack",
                                 "instance_id": 1, "geometry": geometry, "needs_review": False,
                                 "review_status": "reviewed", "provenance": {"origin": "manual", "human_modified": True}})
                (output / "METADATA.json").write_text(json.dumps({"annotations": rows}), encoding="utf-8")
            raw = lifecycle.current_identity(name).raw_identity_digest
            lifecycle.adopt(name, expected_raw_identity=raw)
            lifecycle.approve(name, expected_raw_identity=raw, state=APPROVED_FOR_TRAINING)
            if name.startswith("train/"):
                image_sha = file_digest(root, name)
                save_id, observation_id = uuid.uuid4().hex, uuid.uuid4().hex
                result = FeedbackShape(kind="polygon" if segment else "box", label="crack",
                                       geometry=[[80, 80], [176, 80], [176, 176], [80, 176]] if segment else [80, 80, 176, 176])
                original = FeedbackShape(kind=result.kind, label=result.label, geometry=
                    [[81, 80], [176, 80], [176, 176], [81, 176]] if segment else [81, 80, 176, 176])
                proposal = Proposal(image_sha256=image_sha, annotation_revision="d" * 64, shape=original,
                                    inference={"runner": {"checkpoint_sha256": "b" * 64}}, assignment_labels=["crack"])
                observation = Observation(request_hash="c" * 64, proposal_id=proposal.id, reviewed_empty=False,
                    decision=FeedbackDecision(outcome="corrected", result=result), saved_identity=raw,
                    image_sha256=image_sha, save_id=save_id)
                journal = FeedbackJournal(project_scope=project.scope_id, image=name, save_id=save_id,
                    proposals={proposal.id: proposal}, observations={observation_id: observation})
                location = journal_path(root, name)
                location.parent.mkdir(parents=True, exist_ok=True)
                write_journal(location, journal)
        session = SimpleNamespace(dataset_path=root, labels=["crack"], images=names, _lock=RLock(), app_state=object())
        inventory = build_inventory(session)
        spec = create_snapshot_spec(session, inventory_token=inventory.inventory_token,
                                    stable_image_ids=[row["stable_image_id"] for row in inventory.items])
        sealed = materialization.materialize_snapshot(session, spec, project=project)
        settings = {**partition_planning.DEFAULT_SETTINGS, "policy": "existing", "capture_metadata": False,
                    "visual_similarity": False, "morphology": False}
        rows = partition_store.extract_records(sealed, settings)
        planned = partition_planning.assign(rows, settings)
        frozen = partition_store.freeze(project, sealed.manifest.snapshot_id, rows, planned, settings, review_confirmed=True)
        return {"scope": project.scope_id, "partition_id": frozen["partition_id"], "require_feedback": True}

    def finish(self, body, headers):
        for job in self.poll(body, headers):
            if job["status"] in ("failed", "cancelled", "finished", "requires_intervention"):
                self.assertEqual(job["status"], "finished", job)
                break
        self.wait_for_job()
        run = TrainingRunStore.open(project=self.project_storage).get(job["run_id"]).to_dict()
        self.assertEqual(run["state"], "SUCCEEDED")
        return run

    def verify_revocation_at_launch(self, body, receipt, headers, *, contribution):
        origin = next(origin for row in receipt["members"].values() for origin in row["origins"]
                      if origin["contribution"] == contribution)
        binding = origin["live_sources"][0]
        source = ApplicationStorage.open().open_project(binding["scope"])
        lifecycle = AppOutputLifecycle(source.project_root, binding["labels"])
        relative = binding["path"]
        identity = binding["raw_identity"]
        proposal = {**body, "submission_id": uuid.uuid4().hex}
        reply = self.client.post("/api/trainer/submissions", headers=headers, json=proposal)
        self.assertEqual(reply.status_code, 202, reply.text)
        self.wait_for_job()
        params = {"project_scope": self.scope}
        endpoint = "/api/trainer/submissions/" + proposal["submission_id"]
        ready = self.client.get(endpoint, headers=headers, params=params).json()
        self.assertEqual(ready["status"], "preparation_ready", ready)
        lifecycle.revoke(relative, expected_raw_identity=identity)
        try:
            launch = self.client.post(endpoint + "/launch-prepared", headers=headers,
                                      json={**params, "expected_revision": ready["revision"]})
            self.assertEqual(launch.status_code, 202, launch.text)
            self.wait_for_job()
            failed = self.client.get(endpoint, headers=headers, params=params).json()
            self.assertEqual(failed["status"], "failed", failed)
            self.assertIsNone(failed["run_id"], failed)
            self.assertEqual(failed["error"], "composition_eligibility_changed", failed)
            self.assertEqual(failed["preparation_failure"]["image_name"], relative)
            self.assertEqual(failed["preparation_failure"]["contribution"], contribution)
            print("REVOKED_BEFORE_LAUNCH", contribution, failed, flush=True)
            return failed
        finally:
            lifecycle.approve(relative, expected_raw_identity=identity, state=binding["approval_state"])

    def walk(self, model):
        segment = model.endswith("-seg.pt")
        initial, v0_run, _, _ = self.exercise(model=model, train_only=True, local_epochs=1)
        self.wait_for_job()
        lake = ModelLake(self.project_storage)
        version = lake.register(v0_run["run_id"], "last", name="V0")
        evidence = {"model": model, "versions": [version], "compositions": [], "runs": [v0_run],
                    "evaluations": [], "revocation_rejections": []}
        params = {"project_scope": self.scope}
        headers = {"X-Trainer-Control": self.jobs.token(self.scope)}
        route = "/api/trainer/adaptation-compositions"
        sources = []
        for stage in (1, 2):
            source = self.source(index=stage, segment=segment)
            sources.append(source)
            request = {"version_id": version["id"], "role": "last", "sources": [source],
                       "replay_count": 2, "replay_seed": 42}
            response = self.client.post(route, params=params, headers=headers, json=request)
            self.assertEqual(response.status_code, 200, response.text)
            composition = response.json()
            repeated = self.client.post(route, params=params, headers=headers, json=request)
            self.assertEqual(repeated.status_code, 200, repeated.text)
            self.assertEqual(repeated.json()["snapshot_id"], composition["snapshot_id"])
            self.assertTrue(repeated.json()["reused"])
            receipt = composition["composition"]
            all_origins = [origin for row in receipt["members"].values() for origin in row["origins"]]
            self.assertEqual(sum(origin["contribution"] == "replay" for origin in all_origins), 2)
            self.assertTrue(all(origin["feedback"] for row in receipt["members"].values() if row["role"] == "train"
                                for origin in row["origins"] if origin["contribution"] == "new"))
            if stage == 2:
                cross = self.client.post(route, params=params, headers=headers,
                                              json={**request, "sources": sources[::-1], "replay_count": 0})
                self.assertEqual(cross.status_code, 200, cross.text)
                self.assertEqual({row["scope"] for row in cross.json()["composition"]["contributions"]},
                                 {row["scope"] for row in sources})
                evidence["multi_source_composition"] = cross.json()
            split = composition["split_plan"]
            body = {**initial, "submission_id": uuid.uuid4().hex, "snapshot_id": composition["snapshot_id"],
                    "registered_parent": {"version_id": version["id"], "role": "last"}, "prepare_only": True,
                    "split": {**split["split_policy"], "train_member_ids": split["train_member_ids"],
                              "validation_member_ids": split["validation_member_ids"]}}
            body.pop("checkpoint_reference")
            if stage == 1:
                for contribution in ("new", "replay"):
                    evidence["revocation_rejections"].append(self.verify_revocation_at_launch(
                        body, receipt, headers, contribution=contribution))
            endpoint = "/api/trainer/submissions/" + body["submission_id"]
            response = self.client.post("/api/trainer/submissions", headers=headers, json=body)
            self.assertEqual(response.status_code, 202, response.text)
            self.wait_for_job()
            reopened = training_submissions.TrainingSubmissions()
            self.addCleanup(reopened.close)
            startup = self.client_for(reopened)
            restart_headers = {"X-Trainer-Control": reopened.token(self.scope)}
            ready = startup.get(endpoint, params=params, headers=restart_headers).json()
            self.assertEqual(ready["status"], "preparation_ready", ready)
            launched = self.client.post(endpoint + "/launch-prepared", headers=headers,
                json={**params, "expected_revision": ready["revision"]})
            self.assertEqual(launched.status_code, 202, launched.text)
            run = self.finish(body, headers)
            self.assertEqual(run["plan"]["initialization"]["version_id"], version["id"])
            version = lake.register(run["run_id"], "last", name=f"V{stage}")
            evidence["compositions"].append(composition)
            evidence["versions"].append(version)
            evidence["runs"].append(run)
            print("ADAPTATION", model, stage, composition["snapshot_id"], version["id"], flush=True)
        for domain in evidence["compositions"][-1]["composition"]["independent_tests"]:
            for trained in evidence["runs"]:
                attempt = {**params, "submission_id": uuid.uuid4().hex, "source_run_id": trained["run_id"],
                           "checkpoint_role": "last", "dataset": "independent_test",
                           "snapshot_id": domain["snapshot_id"], "profile": "trusted-local-v1", "device": "cpu",
                           "settings": {"image_size": 96}}
                response = self.client.post("/api/trainer/evaluations", headers=headers, json=attempt)
                self.assertEqual(response.status_code, 202, response.text)
                result = self.finish(attempt, headers)
                version = next(item for item in evidence["versions"] if item["source"]["run_id"] == trained["run_id"])
                state = lake.snapshot()
                attached = lake.attach(version["id"], result["run_id"], revision=state["revision"])
                details = self.client.get(f'/api/trainer/runs/{result["run_id"]}/results', params=params)
                self.assertEqual(details.status_code, 200, details.text)
                evidence["evaluations"].append({"result": details.json(), "attachment": attached})
                print("INDEPENDENT_TEST", model, trained["run_id"], domain["snapshot_id"], result["run_id"], flush=True)
        self.assertIsNone(lake.snapshot()["active"])
        if folder := os.environ.get("CTL_S3_EVIDENCE"):
            (Path(folder) / (model + ".json")).write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    def test_detection(self):
        self.walk("yolov8n.pt")

    def test_instance_segmentation(self):
        self.walk("yolo11n-seg.pt")


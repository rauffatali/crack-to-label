"""Inert request data and fake-only consumption never grant execution authority."""

from dataclasses import FrozenInstanceError
import importlib
import json
import os
import subprocess
import unittest
from unittest.mock import patch

from core.trainer import provider_dataset_publication as p
from models.ultralytics.train import dataset_preparation, execution_adapter as adapter
from tests.models.ultralytics.train.test_dataset_preparation import PreparationFixture


class RequestTests(PreparationFixture, unittest.TestCase):
    def test_committed_request_preserves_sealed_intent_for_fake_only(self):
        dataset = dataset_preparation.prepare_detection_dataset(self.plan, destination=self.destination)
        request = adapter.create_inert_request(self.plan, destination=self.destination,
                                              publication_id=dataset.publication_id)
        value = json.loads(request.description)
        self.assertEqual(value["plan"], self.plan.to_dict())
        self.assertFalse(request.execution_enabled)
        self.assertFalse(request.can_start_training)
        with self.assertRaises(FrozenInstanceError):
            request.description = b"changed"
        fake_seen = []
        def fake_provider(inert):
            fake_seen.append(inert.description)
            return {"status": "simulation_only", "cancelled": True}
        self.assertEqual(fake_provider(request)["status"], "simulation_only")
        self.assertEqual(fake_seen, [request.description])
        self.assertFalse((self.storage / "runs").exists())

    def test_missing_publication_and_invalid_description_are_closed(self):
        with self.assertRaises(p.PublicationError):
            adapter.create_inert_request(self.plan, destination=self.destination, publication_id="1" * 64)
        for value in (b"{}", b'{"command":"arbitrary"}', "not bytes"):
            with self.assertRaises(p.PublicationError):
                adapter.InertDetectionRequest(value)
        self.assertFalse((self.storage / "provider_datasets").exists())

    def test_imports_and_invalid_request_do_not_open_or_launch(self):
        with patch.object(os, "open", side_effect=AssertionError("filesystem")), patch.object(
                subprocess, "Popen", side_effect=AssertionError("launch")):
            importlib.reload(adapter)
            with self.assertRaises(p.PublicationError):
                adapter.InertDetectionRequest(b"{}")

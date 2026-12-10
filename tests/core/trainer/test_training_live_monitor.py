"""Live observations are bounded, ephemeral and never completion authority."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from core.trainer import training_executor_protocol as p, training_run as d
from tests.core.trainer.test_provider_execution import bootstrap, admitted
from tests.core.trainer.test_training_run import header, NONCE, CONTROLLER


def authority():
    value = d._decode(bootstrap()._encoded)
    value["request"]["execution"] = {
        "artifact_policy": {"schema_version": 3},
        "model": {"resource_name": "yolov8n.pt"},
        "producer_staging": {"schema_version": 1, "capacity_bytes": 256 * 1024**2,
                             "inode_limit": 256},
        "recipe_profile": "trusted-local-research-v3",
    }
    return p.ProviderBootstrap.decode(d._canonical(value))


def sample(phase="training", epoch=1, batch=2, batches=4, elapsed_ms=1000, metrics=None):
    return {"phase": phase, "epoch": epoch, "batch": batch, "batches": batches,
            "elapsed_ms": elapsed_ms, "metrics": {} if metrics is None else metrics}


class LiveProtocolTests(unittest.TestCase):
    def test_authenticated_observation_does_not_advance_durable_progress(self):
        auth = authority()
        sender, receiver = p.ProviderProtocol(auth), p.ProviderProtocol(auth)
        admitted(sender)
        admitted(receiver)
        payload = {"completed": 0, "live": sample()}
        frame = sender.encode(p.WORKER, "heartbeat", payload)
        self.assertEqual(receiver.accept(p.WORKER, frame[4:]), payload)
        self.assertEqual(receiver._completed, 0)
        with self.assertRaises(d.TrainingRunError):
            receiver.accept(p.WORKER, frame[4:])
        with self.assertRaises(d.TrainingRunError):
            sender.encode(p.WORKER, "staged_result", {"completed_epochs": 10, "request_sha256": "a"*64})
        sender.encode(p.WORKER, "progress", {"completed": 1, "total": 10})
        sender.encode(p.WORKER, "heartbeat", {"completed": 1, "live":
            sample("epoch_complete", 1, 0, 0, 2000, {"box_map50": 500000})})
        self.assertEqual(sender._completed, 1)

    def test_rejects_wrong_phase_counts_metrics_and_unadmitted_or_historical_samples(self):
        for live in (sample(epoch=2), sample(batch=5), sample(batches=10001),
                     sample(elapsed_ms=-1), sample(metrics={"box_map50": 3}),
                     sample("epoch_complete", 1, 0, 0, metrics={"box_map50": 1}),
                     sample("finalizing", 10, 0, 0), {**sample(), "path": "private"}):
            with self.subTest(live=live):
                session = p.ProviderProtocol(authority())
                admitted(session)
                with self.assertRaises(d.TrainingRunError):
                    session.encode(p.WORKER, "heartbeat", {"completed": 0, "live": live})
        for auth in (bootstrap(), authority()):
            session = p.ProviderProtocol(auth)
            with self.assertRaises(d.TrainingRunError):
                session.encode(p.WORKER, "heartbeat", {"completed": 0, "live": sample()})
        session = p.ProviderProtocol(bootstrap())
        admitted(session)
        with self.assertRaises(d.TrainingRunError):
            session.encode(p.WORKER, "heartbeat", {"completed": 0, "live": sample()})

    def test_live_batch_and_phase_do_not_regress(self):
        session = p.ProviderProtocol(authority())
        admitted(session)
        session.encode(p.WORKER, "heartbeat", {"completed": 0, "live": sample()})
        for live in (sample(batch=1, elapsed_ms=2000), sample(batches=5, elapsed_ms=2000),
                     sample("initializing", 0, 0, 0, 2000)):
            with self.assertRaises(d.TrainingRunError):
                session.encode(p.WORKER, "heartbeat", {"completed": 0, "live": live})
        session.encode(p.WORKER, "progress", {"completed": 1, "total": 10})
        session.encode(p.WORKER, "heartbeat", {"completed": 1, "live":
            sample("saving", 1, 0, 0, 2000)})
        with self.assertRaises(d.TrainingRunError):
            session.encode(p.WORKER, "heartbeat", {"completed": 1, "live":
                sample("validation", 1, 0, 0, 3000)})

    def test_epoch_metrics_are_finite_bounded_and_not_replayed(self):
        session = p.ProviderProtocol(authority())
        admitted(session)
        session.encode(p.WORKER, "progress", {"completed": 1, "total": 10})
        for metrics in ({"box_map50": 1000001}, {"box_loss": -1}, {"unknown": 10}, {"mask_map50": True}):
            with self.assertRaises(d.TrainingRunError):
                session.encode(p.WORKER, "heartbeat", {"completed": 1, "live":
                    sample("epoch_complete", 1, 0, 0, 2000, metrics)})
        session.encode(p.WORKER, "heartbeat", {"completed": 1, "live":
            sample("epoch_complete", 1, 0, 0, 2000, {"box_map50": 500000})})
        with self.assertRaises(d.TrainingRunError):
            session.encode(p.WORKER, "heartbeat", {"completed": 1, "live":
                sample("epoch_complete", 1, 0, 0, 3000, {"box_map50": 600000})})


class WorkerObservationTests(unittest.TestCase):
    def test_callbacks_use_actual_batches_and_post_validation_metrics(self):
        from models.ultralytics.train.live_monitor import TrainingObservations
        emitted = []
        cancelled = Mock()
        clock = Mock(return_value=0)
        observer = TrainingObservations(lambda value, force=False: emitted.append((value, force)), cancelled, clock=clock)
        trainer = SimpleNamespace(epoch=0, train_loader=[1, 2, 3], tloss=object(),
            label_loss_items=lambda _: {"train/box_loss": .4, "train/seg_loss": .6, "train/cls_loss": float("nan")},
            metrics={"metrics/mAP50(B)": .8, "metrics/mAP50-95(M)": .3, "metrics/recall(M)": float("inf")})
        observer.epoch_start(trainer)
        observer.batch_end(trainer)
        self.assertEqual(emitted[-1][0]["batch"], 1)
        self.assertEqual(emitted[-1][0]["batches"], 3)
        validator = SimpleNamespace(training=True)
        observer.validation_start(validator)
        self.assertEqual(emitted[-1][0]["phase"], "validation")
        observer.validation_end(validator)
        self.assertEqual(emitted[-1][0]["phase"], "saving")
        clock.return_value = 3
        observer.epoch_end(trainer)
        self.assertEqual(emitted[-1][0], sample("epoch_complete", 1, 0, 0, 3000,
            {"box_loss": 400000, "seg_loss": 600000, "box_map50": 800000, "mask_map50_95": 300000}))
        observer.validation_start(SimpleNamespace(training=False))
        self.assertEqual(emitted[-1][0]["phase"], "finalizing")
        before = len(emitted)
        observer.epoch_end(trainer)
        self.assertEqual(len(emitted), before)
        self.assertGreaterEqual(cancelled.call_count, 1)

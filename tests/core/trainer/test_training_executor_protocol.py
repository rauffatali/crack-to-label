"""Pure transcript, canonical framing and secret-containment regressions."""

import hashlib
import hmac
import struct
import unittest

from core.trainer import training_executor_protocol as p
from core.trainer import training_run as d
from tests.core.trainer.test_training_run import RUN_ID, STORE_ID, NONCE, CONTROLLER, WORKER


def bootstrap():
    return p.Bootstrap.create(store_id=STORE_ID, scope_id="a" * 64, run_id=RUN_ID,
        launch_nonce=NONCE, controller_id=CONTROLLER, _random_bytes=lambda n: b"k" * n)


class ProtocolTests(unittest.TestCase):
    def reject(self, action):
        with self.assertRaises(d.TrainingRunError) as caught:
            action()
        self.assertEqual(caught.exception.code, "worker_protocol_mismatch")
        self.assertNotIn((b"k" * 32).hex(), str(caught.exception))

    def test_fragmented_bootstrap_and_bounded_buffer(self):
        encoded = bootstrap().frame()
        decoder = p.FrameDecoder()
        values = []
        for byte in encoded:
            values.extend(decoder.feed(bytes([byte])))
            self.assertLessEqual(len(decoder._buffer), 4096)
        decoder.eof()
        self.assertEqual(p.Bootstrap.decode(d._canonical(values[0])), bootstrap())
        self.assertNotIn((b"k" * 32).hex(), repr(bootstrap()))

    def test_success_transcript_roundtrip_and_mac_golden(self):
        sender, receiver = p.Protocol(bootstrap()), p.Protocol(bootstrap())
        for direction, kind, payload in (
            (p.WORKER, "ready", {"worker_identity": WORKER}),
            (p.CONTROLLER, "admit", {"admission_revision": 5}),
            (p.WORKER, "admitted_ack", {"admission_revision": 5}),
            (p.WORKER, "progress", {"completed": 1}),
            (p.WORKER, "result", {"passed": True})):
            frame = sender.encode(direction, kind, payload)
            value = p.FrameDecoder().feed(frame)[0]
            unsigned = {k: v for k, v in value.items() if k != "mac"}
            golden = hmac.new(b"k" * 32, b"crack_to_label_training_executor_protocol_v1\0"
                + direction + d._canonical(unsigned), hashlib.sha256).hexdigest()
            self.assertEqual(value["mac"], golden)
            self.assertEqual(receiver.accept(direction, frame[4:]), payload)
        sender.eof(); receiver.eof()
        self.reject(lambda: sender.encode(p.WORKER, "result", {"passed": True}))

    def test_cancellation_barrier(self):
        session = p.Protocol(bootstrap())
        session.encode(p.WORKER, "ready", {"worker_identity": WORKER})
        session.encode(p.CONTROLLER, "cancel", {})
        self.reject(lambda: session.encode(p.CONTROLLER, "admit", {"admission_revision": 5}))
        session.encode(p.WORKER, "stopped", {})
        session.eof()

    def test_early_cancel(self):
        session = p.Protocol(bootstrap())
        session.encode(p.CONTROLLER, "cancel", {})
        self.reject(lambda: session.encode(p.WORKER, "ready", {"worker_identity": WORKER}))
        session.encode(p.WORKER, "stopped", {})

    def test_invalid_payload_order_and_direction_have_no_effect(self):
        for direction, kind, payload in ((p.WORKER, "progress", {"completed": 1}),
            (p.CONTROLLER, "ready", {"worker_identity": WORKER}),
            (p.CONTROLLER, "admit", {"admission_revision": 0}),
            (p.WORKER, "result", {"passed": 1}), (p.WORKER, "unknown", {})):
            session = p.Protocol(bootstrap())
            self.reject(lambda: session.encode(direction, kind, payload))
            self.assertEqual(session._phase, "initial")
            self.assertEqual(sum(session._sequence.values()), 0)

    def test_binding_mac_and_sequence(self):
        frame = p.Protocol(bootstrap()).encode(p.WORKER, "ready", {"worker_identity": WORKER})
        value = d._decode(frame[4:])
        for field, bad in (("mac", "0" * 64), ("mac", "A" * 64), ("seq", True),
                           ("seq", 2), ("seq", -1), ("run_id", STORE_ID), ("v", True)):
            altered = {**value, field: bad}
            self.reject(lambda: p.Protocol(bootstrap()).accept(p.WORKER, d._canonical(altered)))
        session = p.Protocol(bootstrap())
        session.accept(p.WORKER, frame[4:])
        self.reject(lambda: session.accept(p.WORKER, frame[4:]))
        self.reject(lambda: p.Protocol(bootstrap()).accept(p.CONTROLLER, frame[4:]))

    def test_decoder_rejects_noncanonical_malformed_and_partial(self):
        for encoded in (b'{"x":1,"x":2}', b'{"a": NaN}', b'{"a":1.0}', b'\xef\xbb\xbf{}',
                        b'\xff', b' {}', b'{', b'{}x'):
            self.reject(lambda: p.FrameDecoder().feed(struct.pack(">I", len(encoded)) + encoded))
        for raw in (b"\0", struct.pack(">I", 2) + b"{"):
            decoder = p.FrameDecoder(); decoder.feed(raw)
            self.reject(decoder.eof)
        self.reject(lambda: p.FrameDecoder().feed(struct.pack(">I", 0)))
        self.reject(lambda: p.FrameDecoder().feed(struct.pack(">I", 4097)))

    def test_flood_and_unexpected_eof(self):
        decoder = p.FrameDecoder()
        self.assertEqual(len(decoder.feed(p.pack({}) * 8)), 8)
        self.reject(lambda: decoder.feed(p.pack({})))
        self.assertLessEqual(len(decoder._buffer), 4096)
        self.reject(p.Protocol(bootstrap()).eof)

    def test_bootstrap_strictness_and_randomness(self):
        value = d._decode(bootstrap()._encoded)
        for field, bad in (("key", "K" * 64), ("key", "0" * 63), ("v", True),
                           ("launch_nonce", "../x"), ("extra", 1)):
            self.reject(lambda: p.Bootstrap.decode(d._canonical({**value, field: bad})))
        self.reject(lambda: p.Bootstrap.decode(b" " + bootstrap()._encoded))
        a = p.Bootstrap.create(**{k: v for k, v in value.items() if k not in ("v", "key")})
        b = p.Bootstrap.create(**{k: v for k, v in value.items() if k not in ("v", "key")})
        self.assertNotEqual(a._encoded, b._encoded)

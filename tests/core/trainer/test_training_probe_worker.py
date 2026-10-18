"""Admission authentication, ack-before-operation and bounded transcript tests."""

import struct
import unittest
from unittest import mock

from core.trainer import training_executor_protocol as p
from core.trainer import training_probe_worker as worker
from core.trainer import training_run as d
from tests.core.trainer.test_training_executor_protocol import bootstrap
from tests.core.trainer.test_training_run import WORKER


class Channel:
    def __init__(self, command=None, *, fragment=False, ack_failure=False):
        self.input = bytearray(bootstrap().frame())
        self.frames = []
        self.command = command
        self.fragment = fragment
        self.ack_failure = ack_failure
        self.decoder = p.FrameDecoder()
        self.protocol = p.Protocol(bootstrap())

    def read(self, size, deadline):
        size = 1 if self.fragment else size
        value = bytes(self.input[:size]); del self.input[:size]
        return value

    def write(self, data, deadline):
        for value in self.decoder.feed(data):
            if value['kind'] == 'admitted_ack' and self.ack_failure:
                raise BrokenPipeError('fixture ack failure')
            self.protocol.accept(p.WORKER, d._canonical(value))
            self.frames.append(value['kind'])
            if value['kind'] == 'ready' and self.command:
                if self.command == 'admit':
                    self.input.extend(self.protocol.encode(p.CONTROLLER, 'admit', {'admission_revision': 5}))
                elif self.command == 'cancel':
                    self.input.extend(self.protocol.encode(p.CONTROLLER, 'cancel', {}))
                else:
                    self.input.extend(self.command)


class WorkerTests(unittest.TestCase):
    def test_valid_buffered_admit_returned_at_expiry_never_probes(self):
        for at in (30.0, 31.0):
            channel=Channel('admit'); now=[0.0]; read=channel.read
            def late_read(size, deadline):
                if channel.frames:
                    now[0]=at
                return read(size, deadline)
            channel.read=late_read
            with self.subTest(at=at), mock.patch.object(worker,'_probe',return_value=True) as operation:
                with self.assertRaises(TimeoutError):
                    worker._serve(channel, WORKER, clock=lambda:now[0])
                operation.assert_not_called()
                self.assertEqual(channel.frames,['ready'])

    def test_ack_crossing_admission_deadline_never_probes(self):
        channel=Channel('admit'); now=[0.0]; write=channel.write; read=channel.read
        def before_expiry(size,deadline):
            if channel.frames:
                now[0]=29.0
            return read(size,deadline)
        channel.read=before_expiry
        def slow_ack(data, deadline):
            write(data, deadline)
            if channel.frames[-1]=='admitted_ack':
                now[0]=30.0
        channel.write=slow_ack
        with mock.patch.object(worker,'_probe',return_value=True) as operation:
            with self.assertRaises(TimeoutError):
                worker._serve(channel, WORKER, clock=lambda:now[0])
            operation.assert_not_called()
            self.assertNotIn('result',channel.frames)

    def test_no_probe_before_admit_or_on_eof(self):
        channel = Channel()
        with mock.patch.object(worker, '_probe') as operation:
            with self.assertRaises(EOFError):
                worker._serve(channel, WORKER)
        operation.assert_not_called()
        self.assertEqual(channel.frames, ['ready'])

    def test_fragmented_valid_admit_complete_ack_then_exactly_once(self):
        channel = Channel('admit', fragment=True)
        def probe():
            self.assertEqual(channel.frames, ['ready', 'admitted_ack'])
            return True
        with mock.patch.object(worker, '_probe', side_effect=probe) as operation:
            worker._serve(channel, WORKER)
        operation.assert_called_once_with()
        self.assertEqual(channel.frames, ['ready', 'admitted_ack', 'progress', 'result'])
        channel.protocol.eof()

    def test_cancel_has_zero_operations(self):
        channel = Channel('cancel')
        with mock.patch.object(worker, '_probe') as operation:
            worker._serve(channel, WORKER)
        operation.assert_not_called()
        self.assertEqual(channel.frames, ['ready', 'stopped'])

    def test_failed_ack_has_zero_operations(self):
        with mock.patch.object(worker, '_probe') as operation:
            with self.assertRaises(BrokenPipeError):
                worker._serve(Channel('admit', ack_failure=True), WORKER)
        operation.assert_not_called()

    def test_bad_mac_binding_nonce_sequence_and_truncation(self):
        protocol = p.Protocol(bootstrap())
        protocol.encode(p.WORKER, 'ready', {'worker_identity': WORKER})
        value = d._decode(protocol.encode(p.CONTROLLER, 'admit', {'admission_revision': 5})[4:])
        attacks = [p.pack({**value, field: wrong}) for field, wrong in (
            ('mac', '0'*64), ('run_id', 'f'*32), ('launch_nonce', 'e'*32), ('seq', 2))]
        attacks.extend([b'\0\0', struct.pack('>I', 4097), p.pack(value)[:-1]])
        attacks.extend([p.pack(value)*2, p.pack(value)+b'\0'])
        for attack in attacks:
            with self.subTest(length=len(attack)), mock.patch.object(worker, '_probe') as operation:
                with self.assertRaises((d.TrainingRunError, EOFError)):
                    worker._serve(Channel(attack), WORKER)
                operation.assert_not_called()

    def test_malformed_bootstrap_and_flood(self):
        for data in (p.pack({'v':1}), bootstrap().frame()*9):
            channel = Channel(); channel.input = bytearray(data)
            with mock.patch.object(worker, '_probe') as operation:
                with self.assertRaises(d.TrainingRunError):
                    worker._serve(channel, WORKER)
                operation.assert_not_called()

    def test_deadline_failure_does_not_probe(self):
        channel = Channel()
        original = channel.read
        def read(size, deadline):
            if not channel.input:
                raise TimeoutError('fixture deadline')
            return original(size, deadline)
        channel.read = read
        with mock.patch.object(worker, '_probe') as operation:
            with self.assertRaises(TimeoutError):
                worker._serve(channel, WORKER)
        operation.assert_not_called()

    def test_fixed_probe_and_nonisolated_main_refused(self):
        self.assertTrue(worker._probe())
        self.assertEqual(worker._main(), 2)

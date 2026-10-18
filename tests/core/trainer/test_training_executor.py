"""Private capability, isolation, transcript and owned cleanup regressions."""

import ast
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from core.trainer import training_executor as e
from core.trainer import training_process as process
from core.trainer import training_run as d
from tests.core.trainer.test_training_executor_protocol import bootstrap


class ExecutorTests(unittest.TestCase):
    def test_imports_are_inert(self):
        modules = ['training_executor', 'training_launch_linux', 'training_launch_windows', 'training_probe_worker']
        with mock.patch('subprocess.Popen', side_effect=AssertionError('launch')), mock.patch('os.open', side_effect=AssertionError('open')), mock.patch('threading.Thread.start', side_effect=AssertionError('thread')):
            for name in modules:
                importlib.reload(importlib.import_module('core.trainer.'+name))
        availability = process.ExecutorAvailability()
        self.assertFalse(availability.execution_enabled)
        self.assertFalse(availability.can_start_training)
        self.assertFalse(availability.launch_containment_verified)

    def test_no_caller_selected_command_or_observed_authority(self):
        for value in (None, 123, Path('.'), {'pid': 1}, process.ExecutorAvailability()):
            with self.assertRaises(TypeError):
                e._spawn(runtime=value, bootstrap=bootstrap(), deadline=time.monotonic()+1)
        with self.assertRaises(TypeError):
            e.OwnedChild(None, None, None)
        with self.assertRaises(TypeError):
            e._FixtureCapability(None)
        with self.assertRaises(TypeError):
            e._disposable_fixture(command='anything')

    def test_fixed_absolute_isolated_command(self):
        command = e._worker_command()
        self.assertEqual(command[0], str(Path(sys.executable).resolve()))
        self.assertEqual(command[1:5], ['-I', '-S', '-B', '-u'])
        self.assertTrue(Path(command[-1]).is_absolute())
        self.assertEqual(Path(command[-1]), Path(e.__file__).with_name('training_probe_worker.py').resolve())

    def test_capability_expiry_single_use_and_deadlines(self):
        with e._disposable_fixture() as cap:
            for deadline in (float('nan'), float('inf'), time.monotonic()-1):
                with self.assertRaises((ValueError, TimeoutError)):
                    e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=deadline)
            child = e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            with self.assertRaises(TypeError):
                e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            child.close(); child.close()
            self.assertTrue(child._closed)
        with self.assertRaises(TypeError):
            e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)

    def test_real_admission_hold_then_single_success_and_reap(self):
        with e._disposable_fixture() as cap:
            child = e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            self.assertTrue(child._native.alive())
            with self.assertRaises(TimeoutError):
                child._native.read(4096, time.monotonic()+.1)
            self.assertEqual(child._protocol._phase, 'ready')
            child._admit(admission_revision=7, deadline=time.monotonic()+5)
            self.assertEqual(child._result(deadline=time.monotonic()+5), {'passed':True})
            self.assertEqual(child.exit_code, 0)
            self.assertFalse(child._native.alive())
        self.assertTrue(child._closed)

    def test_bad_wire_and_partial_eof_exit_without_result(self):
        for attack in (b'\0\0\x10\x01', b'\0\0\0\x01{'):
            with self.subTest(attack=attack), e._disposable_fixture() as cap:
                child = e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
                child._native.write(attack, time.monotonic()+1)
                with self.assertRaises(d.TrainingRunError):
                    child.receive(deadline=time.monotonic()+5, expected='result')
                self.assertTrue(child._closed)
            self.assertTrue(child._closed)

    def test_malicious_cwd_and_pythonpath_are_not_worker_roots(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory(prefix='ctl-isolation-') as tmp:
            root = Path(tmp)
            (root/'core').mkdir()
            (root/'core'/'__init__.py').write_text("raise RuntimeError('untrusted core')", encoding='utf8')
            (root/'sitecustomize.py').write_text("raise RuntimeError('untrusted site')", encoding='utf8')
            sentinel = root/'sentinel'; sentinel.write_bytes(b'owner fixture')
            try:
                os.chdir(root)
                with mock.patch.dict(os.environ, {'PYTHONPATH':tmp}), e._disposable_fixture() as cap:
                    child=e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
                    child._admit(admission_revision=1, deadline=time.monotonic()+5)
                    self.assertTrue(child._result(deadline=time.monotonic()+5)['passed'])
            finally:
                os.chdir(original)
            self.assertEqual(sentinel.read_bytes(), b'owner fixture')
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['core','sentinel','sitecustomize.py'])

    def test_no_public_supervisor_or_runtime_mutation(self):
        for module in ('training_executor', 'training_launch_linux', 'training_launch_windows', 'training_probe_worker'):
            source=Path(importlib.import_module('core.trainer.'+module).__file__).read_text()
            tree=ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    self.assertNotIn('training_run_store', ast.unparse(node))
                    if module != 'training_executor':
                        self.assertNotIn('training_runtime', ast.unparse(node))
            self.assertNotIn('TrainingRunSupervisor', source)

    def test_verified_entrypoint_rejects_marker_paths_observers_and_fixture(self):
        from core.trainer.training_runtime import RuntimeBinding
        for value in (None, Path('.'), {'pid':1}, RuntimeBinding(b'{}'), process.ExecutorAvailability()):
            with self.assertRaises(TypeError):
                e._spawn_verified(runtime=value,bootstrap=bootstrap(),deadline=time.monotonic()+1)
        with e._disposable_fixture() as cap:
            with self.assertRaises(TypeError):
                e._spawn_verified(runtime=cap,bootstrap=bootstrap(),deadline=time.monotonic()+1)
            self.assertFalse(cap.used)

    def test_bootstrap_write_failure_closes_creation_owned_resources(self):
        module = importlib.import_module('core.trainer.training_launch_'+('windows' if sys.platform=='win32' else 'linux'))
        original=module._create
        created=[]
        def create(*args, **kwargs):
            native=original(*args, **kwargs); created.append(native)
            native.write=mock.Mock(side_effect=BrokenPipeError('fixture write failure'))
            return native
        with mock.patch.object(module, '_create', side_effect=create), e._disposable_fixture() as cap:
            with self.assertRaises(BrokenPipeError):
                e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
        self.assertTrue(created[0].closed)

    def test_replayed_admission_fails_and_cleans_up(self):
        with e._disposable_fixture() as cap:
            child=e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            child._admit(admission_revision=1, deadline=time.monotonic()+5)
            with self.assertRaises(d.TrainingRunError):
                child._admit(admission_revision=1, deadline=time.monotonic()+5)
            self.assertTrue(child._closed)

    def test_controller_death_ends_worker_in_owned_disposable_scope(self):
        with tempfile.TemporaryDirectory(prefix='ctl-controller-') as tmp:
            root=Path(tmp); sentinel=root/'sentinel'; sentinel.write_bytes(b'preserve')
            command=[sys.executable, '-I', '-S', '-B', '-u', str(Path(__file__).resolve()), '_controller', tmp]
            environment={'TEMP':tmp, 'TMP':tmp}
            if 'SystemRoot' in os.environ:
                environment['SystemRoot']=os.environ['SystemRoot']
            controller=subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, env=environment,
                creationflags=0x08000000 if sys.platform=='win32' else 0)
            pidfd=os.pidfd_open(controller.pid) if sys.platform=='linux' else None
            observer=None
            try:
                deadline=time.monotonic()+10
                ready=root/'ready.json'
                while not ready.exists():
                    if time.monotonic()>=deadline or controller.poll() is not None:
                        self.fail('disposable controller failed to reach ready')
                    time.sleep(.01)
                claim=json.loads(ready.read_text(encoding='utf8'))
                observer=process.verify_live_identity(process.ClaimedIdentity.from_dict(claim))
                self.assertTrue(observer.still_alive())
                (root/'exit').write_bytes(b'exit')
                self.assertEqual(controller.wait(timeout=5), 0)
                deadline=time.monotonic()+3
                while observer.still_alive() and time.monotonic()<deadline:
                    time.sleep(.01)
                self.assertFalse(observer.still_alive(), 'contained worker survived controller death')
                self.assertEqual(sentinel.read_bytes(), b'preserve')
            finally:
                if observer is not None:
                    observer.close()
                if controller.poll() is None:
                    if pidfd is not None:
                        import signal
                        signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                    else:
                        controller.terminate()
                    controller.wait(timeout=5)
                if pidfd is not None:
                    os.close(pidfd)


def _layout_probe():
    with e._disposable_fixture() as cap:
        child=e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
        child._admit(admission_revision=1, deadline=time.monotonic()+5)
        assert child._result(deadline=time.monotonic()+5)=={'passed':True}
    assert child._closed and child.exit_code==0
    print('INSTALLED_LAYOUT_NATIVE_PROBE_PASS')


if __name__ == '__main__':
    if len(sys.argv)==3 and sys.argv[1]=='_controller':
        root=Path(sys.argv[2]); os.environ['TEMP']=str(root); os.environ['TMP']=str(root)
        tempfile.tempdir=None
        with e._disposable_fixture() as cap:
            child=e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            pending=root/'ready.tmp'; pending.write_text(json.dumps(child.identity), encoding='utf8')
            pending.rename(root/'ready.json')
            deadline=time.monotonic()+15
            while not (root/'exit').exists():
                if time.monotonic()>=deadline:
                    raise TimeoutError('controller fixture deadline')
                time.sleep(.01)
            os._exit(0)
    elif len(sys.argv)==2 and sys.argv[1]=='_layout':
        _layout_probe()
    else:
        unittest.main()

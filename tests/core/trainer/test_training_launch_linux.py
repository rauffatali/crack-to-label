"""Linux-native ownership and containment cases; never passed by a Windows skip."""

import ctypes as c
from contextlib import ExitStack, contextmanager
import errno
import json
import os
from pathlib import Path
import platform
import signal
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

from core.trainer import training_executor as e
from core.trainer import training_launch_linux as native
from core.trainer import training_process_linux as identity
from core.trainer import training_run as d
from tests.core.trainer.test_training_executor_protocol import bootstrap


class PreallocationDeadlineTests(unittest.TestCase):
    def test_late_deadline_has_call_bound_proof_before_pipe_or_spawn(self):
        deadline = time.monotonic() + 10
        clock = types.SimpleNamespace(monotonic=lambda: deadline - 1)
        command = e._worker_command(); token = object()
        def late_command():
            clock.monotonic = lambda: deadline
            return command
        with e._disposable_fixture() as cap:
            cap._consume(); e._deadline(deadline)
            with mock.patch.object(native.sys, 'platform', 'linux'), \
                    mock.patch.object(native.identity, '_supported', return_value=True), \
                    mock.patch.object(native, 'time', clock), \
                    mock.patch.object(e, '_worker_command', side_effect=late_command), \
                    mock.patch.object(native.os, 'pipe2', create=True) as pipes, \
                    mock.patch.object(native, '_atomic_spawn') as spawn:
                with self.assertRaises(TimeoutError) as caught:
                    native._create(command, deadline, runtime=cap, _creation_token=token)
            error = caught.exception
            self.assertTrue(native._is_preallocation_deadline(error, cap, deadline, token))
            self.assertFalse(native._is_preallocation_deadline(error, cap, deadline, object()))
            self.assertFalse(native._is_preallocation_deadline(error, object(), deadline, token))
            self.assertFalse(native._is_preallocation_deadline(error, cap, deadline + 1, token))
            self.assertFalse(native._is_preallocation_deadline(TimeoutError(), cap, deadline, token))
            with self.assertRaises(TypeError): native._PreallocationDeadline(None, cap, deadline, token)
            pipes.assert_not_called(); spawn.assert_not_called()
            self.assertIsNone(cap.native)


class LibcCompatibilityTests(unittest.TestCase):
    """Simulated libc boundaries; these do not qualify a native Linux host."""

    def _libc(self, release=b'2.40'):
        functions = ['pidfd_spawn', 'pidfd_getpid',
            'posix_spawn_file_actions_init', 'posix_spawn_file_actions_destroy',
            'posix_spawn_file_actions_adddup2', 'posix_spawn_file_actions_addopen',
            'posix_spawn_file_actions_addclosefrom_np', 'posix_spawn_file_actions_addchdir_np']
        return types.SimpleNamespace(gnu_get_libc_version=mock.Mock(return_value=release),
            **{name: mock.Mock(return_value=0) for name in functions})

    @contextmanager
    def _boundary(self, libc):
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(native.sys, 'platform', 'linux'))
            stack.enter_context(mock.patch.object(native.os, 'P_PIDFD', 3, create=True))
            stack.enter_context(mock.patch.object(native.os, 'waitid', create=True))
            stack.enter_context(mock.patch.object(native.c, 'CDLL', return_value=libc))
            sent = stack.enter_context(mock.patch.object(native.signal, 'pidfd_send_signal', create=True))
            lookup = stack.enter_context(mock.patch.object(native.os, 'pidfd_open', create=True))
            closed = stack.enter_context(mock.patch.object(native.os, 'close'))
            fcntl = types.SimpleNamespace(F_DUPFD_CLOEXEC=1030, fcntl=mock.Mock())
            stack.enter_context(mock.patch.dict(sys.modules, {'fcntl': fcntl}))
            yield fcntl, sent, lookup, closed

    def _unavailable(self, action):
        with self.assertRaises(d.TrainingRunError) as caught:
            action()
        self.assertEqual(caught.exception.code, 'executor_unavailable')

    def test_unverified_239_rejected_before_native_resource_acquisition(self):
        libc = self._libc(b'2.39')
        with self._boundary(libc) as (fcntl, sent, lookup, closed):
            fcntl.fcntl.side_effect = AssertionError('unsupported libc acquired a descriptor')
            self._unavailable(lambda: native._atomic_spawn([], 100, 101, 102, {}))
            fcntl.fcntl.assert_not_called()
            libc.posix_spawn_file_actions_init.assert_not_called()
            libc.pidfd_spawn.assert_not_called()
            sent.assert_not_called()
            lookup.assert_not_called()
            closed.assert_not_called()

    def test_fixed_baselines_are_eligible_without_spawning(self):
        for release in (b'2.40', b'2.41', b'2.44'):
            libc = self._libc(release)
            with self.subTest(release=release), self._boundary(libc):
                self.assertIs(native._spawn_api(), libc)
                libc.pidfd_spawn.assert_not_called()

    def test_ambiguous_or_unsupported_libc_identity_fails_closed(self):
        for release in (b'2.38', b'2.39.99', b'2.39-patched', b'2.40-vendor',
                b'2.40.1', b'02.40', b' 2.40', b'2', b'3.0', b'', b'\xff', None):
            libc = self._libc(release)
            with self.subTest(release=release), self._boundary(libc):
                self._unavailable(native._spawn_api)
                libc.pidfd_spawn.assert_not_called()

    def test_missing_or_invalid_required_symbols_fail_closed(self):
        names = list(vars(self._libc()))
        for name in names:
            for missing in (True, False):
                libc = self._libc()
                if missing:
                    delattr(libc, name)
                else:
                    setattr(libc, name, None)
                with self.subTest(name=name, missing=missing), self._boundary(libc):
                    self._unavailable(native._spawn_api)

    def test_missing_wait_or_signal_capability_fails_closed(self):
        libc = self._libc()
        with self._boundary(libc):
            with mock.patch.object(native, 'os', types.SimpleNamespace(waitid=mock.Mock())):
                self._unavailable(native._spawn_api)
            for target, name in ((native.os, 'waitid'), (native.signal, 'pidfd_send_signal')):
                with self.subTest(name=name), mock.patch.object(target, name, None):
                    self._unavailable(native._spawn_api)
            with mock.patch.object(native.c, 'CDLL', side_effect=OSError('libc unavailable')):
                self._unavailable(native._spawn_api)
        libc.pidfd_spawn.assert_not_called()

    def test_in_spawn_failure_closes_only_caller_duplicates_without_signaling(self):
        for error in (errno.ENOENT, errno.ENOSYS, errno.ENOTSUP):
            libc = self._libc()
            def fail_spawn(result, *args):
                self.assertEqual(result._obj.value, -1)
                return error
            libc.pidfd_spawn.side_effect = fail_spawn
            with self.subTest(error=error), self._boundary(libc) as (fcntl, sent, lookup, closed):
                fcntl.fcntl.side_effect = [110, 111, 112] * 3
                for _ in range(3):
                    action = lambda: native._atomic_spawn(['/fixed/probe'], 100, 101, 102,
                        {'pid': 1, 'boot_id': 'test', 'start_ticks': '1'})
                    if error == errno.ENOENT:
                        with self.assertRaises(OSError) as caught:
                            action()
                        self.assertEqual(caught.exception.errno, error)
                    else:
                        self._unavailable(action)
                self.assertEqual(libc.pidfd_spawn.call_count, 3)
                self.assertEqual(libc.posix_spawn_file_actions_destroy.call_count, 3)
                self.assertEqual(closed.call_args_list, [mock.call(fd) for fd in (110, 111, 112) * 3])
                sent.assert_not_called()
                lookup.assert_not_called()


class AtomicOwnershipTests(unittest.TestCase):
    def test_pipe_close_failure_never_reuses_retired_descriptor_numbers(self):
        process = mock.Mock(pid=123)
        process.wait.return_value = 0
        with mock.patch.object(native.identity, "_identity", return_value={}), \
                mock.patch.object(native.identity, "_alive", return_value=False) as alive, \
                mock.patch.object(native.signal, "SIGKILL", 9, create=True), \
                mock.patch.object(native.os, "close", side_effect=[OSError(errno.EIO, "close"), None, None, None]) as close:
            child = native._Child(process, 110, 111, 112, 113)
            for operation in (child.close, child.alive, child.close):
                with self.assertRaisesRegex(RuntimeError, "cancellation_requires_intervention"):
                    operation()
            self.assertFalse(child.closed)
        self.assertEqual(alive.call_args_list, [mock.call(110), mock.call(110)])
        self.assertEqual(close.call_args_list, [mock.call(fd) for fd in (111, 112, 113, 110)])

    def test_reaped_reused_pid_never_becomes_signaling_authority(self):
        self._simulate_reuse(fail_creation=False)

    def test_failure_cleanup_never_signals_the_unrelated_reference(self):
        self._simulate_reuse(fail_creation=True)

    def test_failed_parent_pipe_handoff_retires_each_descriptor_once(self):
        self._simulate_reuse(fail_creation=True, fail_close=True)

    def _simulate_reuse(self, *, fail_creation, fail_close=False):
        created_pidfd, unrelated_pidfd=901,990
        process=mock.Mock(pid=123,pidfd=created_pidfd)
        process.wait.return_value=0
        fake_identity={'platform':'linux','pid':123,'boot_id':'11111111-1111-4111-8111-111111111111','start_ticks':'1'}
        with e._disposable_fixture() as cap:
            cap._consume()
            pipes=iter([(100,101),(102,103),(104,105)])
            with ExitStack() as stack:
                for target,name,value in [(native.signal,'SIGKILL',9),(native.os,'O_CLOEXEC',0x80000),(native.os,'O_NONBLOCK',0x800),(native.sys,'platform','linux')]:
                    stack.enter_context(mock.patch.object(target,name,value,create=True))
                stack.enter_context(mock.patch.object(native.identity,'_supported',return_value=True))
                stack.enter_context(mock.patch.object(native.identity,'_identity',return_value=fake_identity))
                alive=stack.enter_context(mock.patch.object(native.identity,'_alive',return_value=fail_creation))
                stack.enter_context(mock.patch.object(native.os,'pipe2',create=True,side_effect=lambda flags:next(pipes)))
                closed=stack.enter_context(mock.patch.object(native.os,'close'))
                lookup=stack.enter_context(mock.patch.object(native.os,'pidfd_open',create=True,return_value=unrelated_pidfd))
                stack.enter_context(mock.patch('subprocess.Popen',return_value=process))
                stack.enter_context(mock.patch.object(native,'_atomic_spawn',create=True,return_value=process))
                signal_owned=stack.enter_context(mock.patch.object(native.signal,'pidfd_send_signal',create=True))
                if fail_creation:
                    if fail_close:
                        closed.side_effect = [OSError(errno.EIO, "close")] + [None] * 7
                    else:
                        stack.enter_context(mock.patch.object(native,'_Child',side_effect=OSError('post-create failure')))
                    error_type = RuntimeError if fail_close else OSError
                    with self.assertRaises(error_type) as caught:
                        native._create(e._worker_command(),time.monotonic()+10,runtime=cap)
                    self.assertEqual(signal_owned.call_args.args[0],created_pidfd)
                    lookup.assert_not_called()
                    if fail_close:
                        self.assertEqual(str(caught.exception), "cancellation_requires_intervention")
                        closed.assert_has_calls([mock.call(fd) for fd in (100, 101, 102, 103, 104, 105, created_pidfd)])
                        self.assertEqual(closed.call_count, 7)
                        process.wait.assert_called_once_with(timeout=1)
                    return
                child=None
                try:
                    child=native._create(e._worker_command(),time.monotonic()+10,runtime=cap)
                    self.assertEqual(child.pidfd,created_pidfd)
                    lookup.assert_not_called()
                    signal_owned.assert_not_called()
                finally:
                    if child is not None:
                        alive.return_value=False
                        child.close()


@unittest.skipUnless(sys.platform == 'linux', 'requires real Linux pidfd/PDEATHSIG kernel')
class LinuxLaunchTests(unittest.TestCase):
    def test_repeated_native_exec_failure_has_no_descriptor_or_child_leak(self):
        native._spawn_api()
        script = '''
import errno, os, pathlib, sys
from unittest import mock
sys.path.insert(0, sys.argv[1])
from core.trainer import training_launch_linux as native
from core.trainer.training_probe_worker import _linux_parent
_linux_parent(int(sys.argv[-3]), sys.argv[-2], sys.argv[-1])
native._spawn_api()
fds = []
try:
    for _ in range(3):
        fds.extend(os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK))
    baseline = set(os.listdir('/proc/self/fd'))
    missing = str(pathlib.Path(sys.argv[2]) / 'nonexistent-executable')
    parent = native.identity._identity(os.getpid())
    with mock.patch.object(native.signal, 'pidfd_send_signal', side_effect=AssertionError('unexpected signal')), mock.patch.object(os, 'pidfd_open', side_effect=AssertionError('numeric lookup')), mock.patch.object(os, 'waitpid', side_effect=AssertionError('numeric wait')):
        for _ in range(20):
            try:
                native._atomic_spawn([missing], fds[0], fds[3], fds[5], parent)
            except OSError as error:
                assert error.errno == errno.ENOENT, error
            else:
                raise AssertionError('missing executable unexpectedly launched')
            assert set(os.listdir('/proc/self/fd')) == baseline, 'pidfd or duplicate leaked'
            try:
                os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG)
            except ChildProcessError:
                pass
            else:
                raise AssertionError('unreaped or live child remains')
finally:
    for fd in fds:
        os.close(fd)
pathlib.Path(sys.argv[2], 'passed').write_bytes(b'cleanup confirmed')
'''
        with tempfile.TemporaryDirectory(prefix='ctl-glibc-') as owned:
            fds = []
            process = child = None
            try:
                for _ in range(3):
                    fds.extend(os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK))
                parent = identity._identity(os.getpid())
                command = [sys.executable, '-I', '-S', '-B', '-c', script,
                    str(Path(native.__file__).resolve().parents[2]), owned]
                process = native._atomic_spawn(command, fds[0], fds[3], fds[5], parent)
                child = native._Child(process, process.pidfd, fds[2], fds[1], fds[4])
                retained = {child.incoming, child.outgoing, child.errors}
                fds = [fd for fd in fds if fd not in retained]
                for fd in list(fds):
                    os.close(fd)
                    fds.remove(fd)
                self.assertEqual(child.wait(time.monotonic() + 15), 0)
                self.assertEqual(Path(owned, 'passed').read_bytes(), b'cleanup confirmed')
            finally:
                try:
                    if child is not None:
                        child.close()
                    elif process is not None:
                        try:
                            if identity._alive(process.pidfd):
                                signal.pidfd_send_signal(process.pidfd, signal.SIGKILL)
                            process.wait(timeout=2)
                        finally:
                            os.close(process.pidfd)
                finally:
                    for fd in fds:
                        os.close(fd)

    def test_required_native_support_is_not_optional(self):
        self.assertTrue(identity._supported(), 'executor_unavailable: required pidfd support missing')
        self.assertTrue(callable(native._spawn_api().pidfd_spawn))

    def test_atomic_creation_while_sigchld_is_explicitly_ignored(self):
        previous=signal.signal(signal.SIGCHLD,signal.SIG_IGN)
        try:
            with e._disposable_fixture() as cap:
                try:
                    with mock.patch.object(os,'pidfd_open',side_effect=AssertionError('numeric PID lookup')):
                        child=e._spawn(runtime=cap,bootstrap=bootstrap(),deadline=time.monotonic()+10)
                finally:
                    signal.signal(signal.SIGCHLD,previous)
                child._admit(admission_revision=1,deadline=time.monotonic()+5)
                self.assertTrue(child._result(deadline=time.monotonic()+5)['passed'])
        finally:
            signal.signal(signal.SIGCHLD,previous)

    def test_atomic_creation_while_sa_nocldwait_is_set(self):
        class Action(c.Structure):
            _fields_=[('handler',c.c_void_p),('mask',c.c_ulong*(128//c.sizeof(c.c_ulong))),('flags',c.c_int),('restorer',c.c_void_p)]
        libc=native._spawn_api(); api=libc.sigaction
        api.argtypes=[c.c_int,c.POINTER(Action),c.POINTER(Action)]; api.restype=c.c_int
        previous=Action(); self.assertEqual(api(signal.SIGCHLD,None,c.byref(previous)),0)
        altered=Action.from_buffer_copy(previous); altered.flags |= 2
        self.assertEqual(api(signal.SIGCHLD,c.byref(altered),None),0)
        try:
            with e._disposable_fixture() as cap:
                try:
                    with mock.patch.object(os,'pidfd_open',side_effect=AssertionError('numeric PID lookup')):
                        child=e._spawn(runtime=cap,bootstrap=bootstrap(),deadline=time.monotonic()+10)
                finally:
                    self.assertEqual(api(signal.SIGCHLD,c.byref(previous),None),0)
                child._admit(admission_revision=1,deadline=time.monotonic()+5)
                self.assertTrue(child._result(deadline=time.monotonic()+5)['passed'])
        finally:
            self.assertEqual(api(signal.SIGCHLD,c.byref(previous),None),0)

    def test_real_pidfd_identity_exit_and_descriptor_cleanup(self):
        before=len(os.listdir('/proc/self/fd'))
        with e._disposable_fixture() as cap:
            child=e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            self.assertEqual(child.creation_identity, child.identity)
            child._admit(admission_revision=1, deadline=time.monotonic()+5)
            self.assertTrue(child._result(deadline=time.monotonic()+5)['passed'])
        self.assertEqual(len(os.listdir('/proc/self/fd')), before)
        with self.assertRaises(ChildProcessError):
            os.waitpid(child.identity['pid'], os.WNOHANG)

    def test_claim_mismatch_never_acquires_stop_authority(self):
        with e._disposable_fixture() as cap:
            child=e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            with self.assertRaises(d.TrainingRunError):
                child._native.verify_worker({**child.identity, 'start_ticks':'1'})
            self.assertTrue(child._native.alive())

    def test_term_and_kill_use_only_creation_pidfd(self):
        with e._disposable_fixture() as cap:
            child=e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            with mock.patch.object(native.signal, 'pidfd_send_signal', wraps=signal.pidfd_send_signal) as sent:
                child._native.close()
            self.assertEqual(sent.call_args_list[0].args, (child._native.pidfd, signal.SIGTERM))
            self.assertTrue(child._native.closed)

    def test_pipe_backpressure_is_bounded(self):
        with e._disposable_fixture() as cap:
            child=e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            # A malformed prefix forces an early, contained worker failure.
            with self.assertRaises((BrokenPipeError, TimeoutError)):
                child._native.write(b'x'*(1024*1024), time.monotonic()+.2)

    def test_stopped_worker_requires_pidfd_kill_escalation(self):
        self._stop_kill_evidence(confirmed_stop=True)

    def test_immediate_stop_close_ordering_is_diagnostic(self):
        self._stop_kill_evidence(confirmed_stop=False)

    def _stop_kill_evidence(self, *, confirmed_stop):
        started = time.monotonic()
        trace = {'case': 'B_confirmed_stop' if confirmed_stop else 'A_immediate_close',
            'escalation_qualification': confirmed_stop, 'events': [], 'dropped': 0,
            'environment': {'os': platform.freedesktop_os_release(),
                'kernel': platform.release(), 'machine': platform.machine(),
                'python': sys.version, 'glibc': native._spawn_api().gnu_get_libc_version().decode(),
                'sigchld': repr(signal.getsignal(signal.SIGCHLD))}}

        def record(event, **details):
            if len(trace['events']) < 512:
                trace['events'].append({'t': round(time.monotonic() - started, 6),
                    'event': event, **details})
            else:
                trace['dropped'] += 1

        send_signal, waitid, poll = signal.pidfd_send_signal, os.waitid, native.select.poll
        wait_child, alive = native._Child.wait, native._Child.alive
        signals = []

        def observed_signal(fd, sig, *args, **kwargs):
            record('signal_send', fd=fd, signal=int(sig))
            signals.append((fd, sig))
            try:
                result = send_signal(fd, sig, *args, **kwargs)
            except BaseException as error:
                record('signal_error', error=repr(error))
                raise
            record('signal_result', result=result)
            return result

        def observed_waitid(kind, fd, options):
            try:
                result = waitid(kind, fd, options)
            except BaseException as error:
                record('waitid_error', fd=fd, options=options, error=repr(error))
                raise
            record('waitid', fd=fd, kind=kind, options=options,
                result=None if result is None else list(result))
            return result

        class ObservedPoll:
            def __init__(self):
                self.delegate = poll()

            def __getattr__(self, name):
                return getattr(self.delegate, name)

            def poll(self, *args, **kwargs):
                result = self.delegate.poll(*args, **kwargs)
                record('poll', args=args, result=result)
                return result

        def observed_alive(child):
            result = alive(child)
            record('alive', fd=child.pidfd, result=result)
            return result

        def observed_wait(child, deadline):
            record('wait_begin', fd=child.pidfd, remaining=deadline - time.monotonic())
            try:
                result = wait_child(child, deadline)
            except BaseException as error:
                record('wait_error', error=repr(error))
                raise
            record('wait_result', exit_code=result)
            return result

        owned = None
        try:
            with tempfile.TemporaryDirectory(prefix='ctl-pidfd-evidence-') as owned:
                sentinel = Path(owned, 'sentinel')
                sentinel.write_bytes(b'fixture boundary')
                with mock.patch.object(tempfile, 'tempdir', owned):
                    with e._disposable_fixture() as cap:
                        child = e._spawn(runtime=cap, bootstrap=bootstrap(),
                            deadline=time.monotonic() + 10)
                        process = child._native
                        record('spawn_ready', pidfd=process.pidfd,
                            process_pidfd=process.process.pidfd, identity=child.creation_identity)
                        backup = os.dup(process.pidfd)
                        descriptors = (process.incoming, process.outgoing, process.errors, process.pidfd)
                        emergency = False
                        try:
                            self.assertEqual(process.pidfd, process.process.pidfd)
                            with ExitStack() as stack:
                                stack.enter_context(mock.patch.object(signal, 'pidfd_send_signal', observed_signal))
                                stack.enter_context(mock.patch.object(os, 'waitid', observed_waitid))
                                stack.enter_context(mock.patch.object(native.select, 'poll', ObservedPoll))
                                stack.enter_context(mock.patch.object(native._Child, 'alive', observed_alive))
                                stack.enter_context(mock.patch.object(native._Child, 'wait', observed_wait))
                                signal.pidfd_send_signal(process.pidfd, signal.SIGSTOP)
                                if confirmed_stop:
                                    deadline = time.monotonic() + 2
                                    options = os.WSTOPPED | os.WEXITED | os.WNOHANG | os.WNOWAIT
                                    while True:
                                        status = os.waitid(os.P_PIDFD, process.pidfd, options)
                                        if status is not None:
                                            record('stop_observation', code=status.si_code,
                                                status=status.si_status, pid=status.si_pid)
                                            self.assertEqual(status.si_pid, child.creation_identity['pid'])
                                            self.assertEqual(status.si_code, os.CLD_STOPPED,
                                                'child exited before stop acknowledgement')
                                            self.assertEqual(status.si_status, signal.SIGSTOP)
                                            break
                                        self.assertLess(time.monotonic(), deadline,
                                            'creation-pidfd stop acknowledgement timed out')
                                        time.sleep(.005)
                                    self.assertTrue(process.alive(), 'confirmed-stopped child is not live')
                                process.close()
                            record('primary_close', closed=process.closed, exit_code=process.exit_code,
                                reaped_returncode=process.process.returncode)
                            if confirmed_stop:
                                self.assertEqual(signals, [(process.pidfd, sig) for sig in
                                    (signal.SIGSTOP, signal.SIGTERM, signal.SIGKILL)])
                                self.assertEqual(process.exit_code, -signal.SIGKILL)
                            else:
                                record('diagnostic_only', escalation_qualified=False)
                            self.assertTrue(process.closed)
                            self.assertIsNotNone(process.process.returncode)
                            for fd in descriptors:
                                with self.assertRaises(OSError) as caught:
                                    os.fstat(fd)
                                self.assertEqual(caught.exception.errno, errno.EBADF)
                            record('primary_descriptors_closed', fds=descriptors)
                        finally:
                            # Keep creation-derived authority if close fails or closes its pidfd.
                            try:
                                readiness = poll()
                                readiness.register(backup, native.select.POLLIN)
                                events = readiness.poll(0)
                                record('cleanup_poll', fd=backup, result=events)
                                if not events:
                                    emergency = True
                                    record('emergency_cleanup_kill', fd=backup)
                                    send_signal(backup, signal.SIGKILL)
                                if process.process.returncode is None:
                                    reaper = (native._PidfdProcess(backup, process.process.libc)
                                        if process.closed else process.process)
                                    record('cleanup_reap', exit_code=reaper.wait(timeout=2))
                                if not process.closed:
                                    process.close()
                            finally:
                                os.close(backup)
                                record('backup_closed', fd=backup)
                        self.assertFalse(emergency, 'primary close required emergency fixture cleanup')
                self.assertEqual(sentinel.read_bytes(), b'fixture boundary')
                self.assertEqual(list(Path(owned).iterdir()), [sentinel])
                record('fixture_cleanup', sentinel_unchanged=True, disposable_root_removed=True)
            record('evidence_root_removed', result=not Path(owned).exists())
            self.assertFalse(Path(owned).exists())
            self.assertEqual(trace['dropped'], 0, 'diagnostic event limit exceeded')
        except BaseException as error:
            record('case_error', error=repr(error))
            raise
        finally:
            if owned is not None:
                record('final_root_state', removed=not Path(owned).exists())
            print('PIDFD_STOP_KILL_EVIDENCE ' + json.dumps(trace, sort_keys=True), flush=True)

    def test_no_preexec_or_pid_signal_fallback(self):
        source=Path(native.__file__).read_text()
        self.assertNotIn('preexec_fn=', source)
        self.assertNotIn('os.kill(', source)
        with self.assertRaises(TypeError):
            native._create(['arbitrary'], time.monotonic()+1)

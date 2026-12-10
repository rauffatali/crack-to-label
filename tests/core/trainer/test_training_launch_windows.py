"""Ordinary-user real job/handle-list creation and overlapped transport cases."""

import ctypes as c
from ctypes import wintypes as w
import os
from pathlib import Path
import sys
import time
import types
import unittest
from unittest import mock

from core.trainer import training_executor as e
from core.trainer import training_launch_windows as native
from core.trainer import training_run as d
from tests.core.trainer.test_training_executor_protocol import bootstrap


class PreallocationDeadlineTests(unittest.TestCase):
    def test_late_deadline_has_call_bound_proof_before_native_api(self):
        deadline = time.monotonic() + 10
        clock = types.SimpleNamespace(monotonic=lambda: deadline - 1)
        command = e._worker_command(); token = object()
        def late_command():
            clock.monotonic = lambda: deadline
            return command
        with e._disposable_fixture() as cap:
            cap._consume(); e._deadline(deadline)
            with mock.patch.object(native, 'time', clock), \
                    mock.patch.object(e, '_worker_command', side_effect=late_command), \
                    mock.patch.object(native, '_api') as allocation:
                with self.assertRaises(TimeoutError) as caught:
                    native._create(command, deadline, runtime=cap, _creation_token=token)
            error = caught.exception
            self.assertTrue(native._is_preallocation_deadline(error, cap, deadline, token))
            self.assertFalse(native._is_preallocation_deadline(error, cap, deadline, object()))
            self.assertFalse(native._is_preallocation_deadline(error, object(), deadline, token))
            self.assertFalse(native._is_preallocation_deadline(error, cap, deadline + 1, token))
            self.assertFalse(native._is_preallocation_deadline(TimeoutError(), cap, deadline, token))
            with self.assertRaises(TypeError): native._PreallocationDeadline(None, cap, deadline, token)
            allocation.assert_not_called()
            self.assertIsNone(cap.native)


@unittest.skipUnless(sys.platform == 'win32', 'requires real Windows jobs and overlapped named pipes')
class WindowsLaunchTests(unittest.TestCase):
    def test_trusted_cuda_adaptive_job_limit_is_enforced_by_windows(self):
        from core.trainer import training_capacity as capacity, training_gpu as gpu
        from tests.core.trainer.test_local_cuda_training import local_settings
        from tests.core.trainer.test_training_capacity import mock_virtual_memory
        from tests.core.trainer.test_training_gpu import GPURequestTests
        value, _ = GPURequestTests().request()
        value.update(recipe_profile=capacity.LOCAL_RESEARCH_RECIPE, execution_profile="trusted-local-v1")
        value["plan"]["research_settings"] = local_settings(True)
        value["accelerator"]["profile"] = gpu.TRUSTED_PROFILE
        gib = 1 << 30
        stage = types.SimpleNamespace(request=types.SimpleNamespace(to_dict=lambda: value),
                                      budget=types.SimpleNamespace(process_memory_bytes=8*gib))
        with mock_virtual_memory(total=32*gib, available=12*gib):
            limits = native._job_limits(stage)
        self.assertEqual(limits.job_memory, 10*gib)
        self.assertEqual(limits.basic.flags, 0x2000 | 0x200 | 0x8 | 0x4)
        self.assertEqual(limits.basic.active, 8)
        self.assertEqual(limits.basic.job_time, capacity.production_timing(value).cpu*10_000_000)
        k = native._api()
        job = native._handle(k.CreateJobObjectW(None, None))
        try:
            self.assertTrue(k.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)))
            observed = native._JobLimit()
            self.assertTrue(k.QueryInformationJobObject(job, 9, c.byref(observed), c.sizeof(observed), None))
            self.assertEqual(observed.job_memory, 10*gib)
            self.assertEqual(observed.basic.flags & limits.basic.flags, limits.basic.flags)
        finally:
            self.assertTrue(k.CloseHandle(job))
        value["recipe_profile"] = capacity.TRUSTED_RESEARCH_RECIPE
        self.assertEqual(native._job_limits(stage).job_memory, gpu.HOST_MEMORY)
        del value["accelerator"]
        self.assertEqual(native._job_limits(stage).job_memory, 8*gib)

    def test_repeated_interruption_preserves_live_io_until_late_completion(self):
        k=native._api(); read=k.ReadFile; retained=[]
        k.GetCurrentProcess.argtypes=[]; k.GetCurrentProcess.restype=w.HANDLE
        k.DuplicateHandle.argtypes=[w.HANDLE,w.HANDLE,w.HANDLE,w.LPVOID,w.DWORD,w.BOOL,w.DWORD]
        k.DuplicateHandle.restype=w.BOOL
        parent,endpoint=native._pipe_pair(); client=native._Pipe(endpoint)
        def keep_read(handle,buffer,size,count,overlapped):
            event=w.HANDLE()
            self.assertTrue(k.DuplicateHandle(k.GetCurrentProcess(),overlapped._obj.event,k.GetCurrentProcess(),c.byref(event),0,False,2))
            retained.append((buffer,overlapped._obj,event.value))
            return read(handle,buffer,size,count,overlapped)
        def not_yet_cancelled(*args):
            c.set_last_error(1168)
            return False
        try:
            with mock.patch.object(native,'_api',return_value=k), mock.patch.object(k,'ReadFile',side_effect=keep_read), mock.patch.object(k,'WaitForSingleObject',side_effect=KeyboardInterrupt('repeated interruption')), mock.patch.object(k,'CancelIoEx',side_effect=not_yet_cancelled):
                with self.assertRaises((KeyboardInterrupt,RuntimeError)) as caught:
                    parent.read(1,time.monotonic()+1)
            self.assertIsInstance(caught.exception,RuntimeError)
            self.assertIn('cancellation_requires_intervention',str(caught.exception))
            self.assertTrue(parent.pending)
            record=parent._pending_io
            self.assertIn(record,native._UNFINISHED)
            self.assertIs(record.buffer,retained[0][0])
            self.assertIs(record.overlapped,retained[0][1])
            self.assertEqual(k.WaitForSingleObject(record.event,0),258)
            client.write(b'z',time.monotonic()+1)
            self.assertEqual(k.WaitForSingleObject(record.event,1000),0)
            self.assertEqual(record.buffer.raw[:1],b'z')
        finally:
            # Drain independently retained kernel references before closing endpoints.
            for buffer,overlapped,event in retained:
                k.CancelIoEx(parent.handle,c.byref(overlapped))
                self.assertEqual(k.WaitForSingleObject(event,1000),0)
                count=w.DWORD()
                done=k.GetOverlappedResult(parent.handle,c.byref(overlapped),c.byref(count),False)
                self.assertTrue(done or c.get_last_error()==995)
                self.assertTrue(k.CloseHandle(event))
            parent.close(); client.close()
        self.assertFalse(parent.pending)
        self.assertFalse(native._UNFINISHED)

    def test_interruption_after_real_pending_submission_drains_before_release(self):
        k=native._api(); wait=k.WaitForSingleObject
        k.GetCurrentProcess.argtypes=[]; k.GetCurrentProcess.restype=w.HANDLE
        k.DuplicateHandle.argtypes=[w.HANDLE,w.HANDLE,w.HANDLE,w.LPVOID,w.DWORD,w.BOOL,w.DWORD]
        k.DuplicateHandle.restype=w.BOOL
        read=k.ReadFile
        parent, endpoint=native._pipe_pair(); client=native._Pipe(endpoint)
        try:
            for exception in (KeyboardInterrupt, RuntimeError, KeyboardInterrupt):
                interrupted=[False]; cancellations=[]; cancel=k.CancelIoEx
                retained=[]
                def retain_read(handle,buffer,size,count,overlapped):
                    event=w.HANDLE()
                    self.assertTrue(k.DuplicateHandle(k.GetCurrentProcess(),overlapped._obj.event,k.GetCurrentProcess(),c.byref(event),0,False,2))
                    retained.append((buffer,overlapped._obj,event.value))
                    return read(handle,buffer,size,count,overlapped)
                def interrupt(handle, milliseconds):
                    if not interrupted[0]:
                        interrupted[0]=True
                        raise exception('injected pending wait interruption')
                    return wait(handle,milliseconds)
                def cancel_pending(handle, overlapped):
                    cancellations.append(handle)
                    return cancel(handle,overlapped)
                try:
                    with mock.patch.object(native,'_api',return_value=k), mock.patch.object(k,'WaitForSingleObject',side_effect=interrupt), mock.patch.object(k,'CancelIoEx',side_effect=cancel_pending), mock.patch.object(k,'ReadFile',side_effect=retain_read):
                        with self.assertRaises(exception):
                            parent.read(1,time.monotonic()+1)
                    self.assertEqual(cancellations,[parent.handle])
                    self.assertFalse(parent.pending)
                    self.assertFalse(native._UNFINISHED)
                    client.write(b'z',time.monotonic()+1)
                    self.assertEqual(parent.read(1,time.monotonic()+1),b'z')
                finally:
                    # Retain kernel-referenced storage until native completion is confirmed.
                    for buffer,overlapped,event in retained:
                        k.CancelIoEx(parent.handle,c.byref(overlapped))
                        self.assertEqual(wait(event,1000),0)
                        count=w.DWORD()
                        done=k.GetOverlappedResult(parent.handle,c.byref(overlapped),c.byref(count),False)
                        self.assertTrue(done or c.get_last_error()==995)
                        self.assertTrue(k.CloseHandle(event))

        finally:
            try:
                parent.close()
            finally:
                client.close()

    def test_actual_creation_has_both_job_and_explicit_endpoint_attributes(self):
        k=native._api(); original=k.UpdateProcThreadAttribute; attributes={}
        def update(attribute_list, flags, attribute, value, size, previous, required):
            if attribute in (0x2000D,0x20002):
                count=size//c.sizeof(w.HANDLE)
                attributes[attribute]=list(c.cast(value,c.POINTER(w.HANDLE))[:count])
            return original(attribute_list,flags,attribute,value,size,previous,required)
        with mock.patch.object(native,'_api',return_value=k), mock.patch.object(k,'UpdateProcThreadAttribute',side_effect=update), e._disposable_fixture() as cap:
            child=e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            self.assertEqual(attributes[0x2000D],[child._native.job])
            self.assertEqual(len(attributes[0x20002]),3)
            self.assertNotIn(child._native.job,attributes[0x20002])

    def test_failed_atomic_job_attribute_never_creates_a_process(self):
        k=native._api()
        def unsupported(*args):
            c.set_last_error(50)
            return False
        with mock.patch.object(native,'_api',return_value=k), mock.patch.object(k,'UpdateProcThreadAttribute',side_effect=unsupported), mock.patch.object(k,'CreateProcessW',wraps=k.CreateProcessW) as creation, e._disposable_fixture() as cap:
            with self.assertRaises(OSError):
                e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            creation.assert_not_called()

    def test_real_creation_job_membership_filetime_and_success(self):
        with e._disposable_fixture() as cap:
            child=e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            k=native._api(); member=w.BOOL(); flags=w.DWORD()
            self.assertTrue(k.IsProcessInJob(child._native.process, child._native.job, c.byref(member)))
            self.assertTrue(member.value)
            self.assertTrue(k.GetHandleInformation(child._native.job, c.byref(flags)))
            self.assertFalse(flags.value & 1)
            self.assertEqual(native._identity(child._native.process), child.creation_identity)
            child._admit(admission_revision=1, deadline=time.monotonic()+5)
            self.assertTrue(child._result(deadline=time.monotonic()+5)['passed'])
        self.assertTrue(child._native.closed)
        self.assertIsNone(child._native.job)
        self.assertIsNone(child._native.process)

    def test_foreign_pid_and_birth_mismatch_rejected_without_signaling(self):
        with e._disposable_fixture() as cap:
            child=e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
            for claim in ({**child.identity, 'creation_filetime':'1'}, {**child.identity, 'pid':os.getpid()}):
                with self.assertRaises(d.TrainingRunError):
                    child._native.verify_worker(claim)
            self.assertTrue(child._native.alive())

    def test_overlapped_timeout_cancel_completes_and_pipe_reusable(self):
        parent, endpoint=native._pipe_pair()
        client=native._Pipe(endpoint)
        try:
            with self.assertRaises(TimeoutError):
                parent.read(1, time.monotonic()+.05)
            self.assertFalse(parent.pending)
            client.write(b'z', time.monotonic()+1)
            self.assertEqual(parent.read(1, time.monotonic()+1), b'z')
            self.assertFalse(native._UNFINISHED)
        finally:
            client.close(); parent.close()

    def test_real_short_reads_fragmentation_and_backpressure(self):
        parent, endpoint=native._pipe_pair(); client=native._Pipe(endpoint)
        try:
            for byte in b'fragment':
                client.write(bytes([byte]), time.monotonic()+1)
                self.assertEqual(parent.read(4096, time.monotonic()+1), bytes([byte]))
            with self.assertRaises(TimeoutError):
                parent.write(b'x'*(1024*1024), time.monotonic()+.1)
            self.assertFalse(parent.pending)
        finally:
            client.close(); parent.close()

    def test_partial_creation_failure_releases_handles_and_contained_child(self):
        k=native._api()
        k.GetCurrentProcess.argtypes=[]; k.GetCurrentProcess.restype=w.HANDLE
        k.GetProcessHandleCount.argtypes=[w.HANDLE, w.LPVOID]; k.GetProcessHandleCount.restype=w.BOOL
        def count():
            value=w.DWORD(); self.assertTrue(k.GetProcessHandleCount(k.GetCurrentProcess(), c.byref(value)))
            return value.value
        # Warm up native library/CRT caches before comparing owned resources.
        with e._disposable_fixture() as cap:
            e._spawn(runtime=cap, bootstrap=bootstrap(), deadline=time.monotonic()+10)
        baseline=count()
        for _ in range(3):
            with mock.patch.object(native, '_Child', side_effect=OSError('fixture post-create fault')), e._disposable_fixture() as cap:
                cap._consume()
                with self.assertRaises(OSError):
                    native._create(e._worker_command(), time.monotonic()+10, runtime=cap)
        self.assertEqual(count(), baseline)

    def test_stderr_budget_uses_discarded_native_pipe_data(self):
        parent, endpoint=native._pipe_pair(); client=native._Pipe(endpoint)
        child=object.__new__(native._Child); child.errors=parent; child.error_bytes=0
        try:
            for _ in range(4):
                client.write(b'e'*4096, time.monotonic()+1); child._stderr()
            client.write(b'e', time.monotonic()+1)
            with self.assertRaisesRegex(RuntimeError, 'stderr budget'):
                child._stderr()
            self.assertEqual(child.error_bytes, 16385)
        finally:
            client.close(); parent.close()

    def test_no_fallback_and_required_atomic_attributes(self):
        source=Path(native.__file__).read_text()
        self.assertIn('0x2000D', source); self.assertIn('0x20002', source)
        self.assertNotIn('AssignProcessToJobObject', source)
        self.assertNotIn('subprocess.Popen', source)
        with self.assertRaises(TypeError):
            native._create(['arbitrary'], time.monotonic()+1)

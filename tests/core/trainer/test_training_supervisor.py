"""Durable probe barriers, cancellation, retained ownership and native integration."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from core.storage import ApplicationStorage
from core.trainer import dataset_split_plan as split
from core.trainer import training_executor as e
from core.trainer import training_executor_protocol as protocol
from core.trainer import training_plan_builder as builder
from core.trainer import training_process as process
from core.trainer import training_run as d
from core.trainer import training_run_service as service
from core.trainer import training_run_store as stores
from core.trainer import training_runtime as runtime
from core.trainer import training_supervisor as s
from tests.core.trainer.test_materialization import SnapshotFixture
from tests.core.trainer.test_training_plan import intent_values
from tests.core.trainer.test_training_run import NONCE, CONTROLLER


class Fixture(SnapshotFixture):
    def setUp(self):
        super().setUp()
        self.use_project_storage()
        home = mock.patch.object(Path, "home", side_effect=AssertionError("real home forbidden"))
        home.start(); self.addCleanup(home.stop)
        self.snapshot = self.materialize()
        ids = sorted(m.stable_image_id for m in self.snapshot.manifest.members)
        wire = split.create_dataset_split_plan(self.snapshot.manifest.snapshot_id,
            {"kind":"explicit", "policy_version":1, "train_member_ids":ids[:-1],
             "validation_member_ids":ids[-1:]}, root=self.storage)["split_plan"]
        self.plan = builder.create_training_plan(root=self.storage,
                                                **intent_values(split.dataset_split_plan_from_dict(wire)))
        self.store = stores.TrainingRunStore.initialize(project=self.project_storage)
        self.run = service.create_training_run(self.plan, store=self.store)
        self.supervisor = s.TrainingRunSupervisor(self.store)
        self.sentinel = self.workspace / "outside-sentinel"
        self.sentinel.write_bytes(b"preserve outside runtime")
        self.addCleanup(self.check_cleanup)

    def check_cleanup(self):
        self.assertEqual(self.sentinel.read_bytes(), b"preserve outside runtime")
        self.supervisor.close()
        self.assertFalse(any(o.supervisor is self.supervisor for o in s._RETAINED_OWNERS.values()))

    def error(self, code, action):
        with self.assertRaises(d.TrainingRunError) as caught:
            action()
        self.assertEqual(caught.exception.code, code)

    def start(self):
        return self.supervisor.start(self.run.run_id, expected_revision=1)

    def cancel_current(self):
        run = self.store.get(self.run.run_id)
        return self.supervisor.cancel(run.run_id, expected_revision=run.revision)

    def inventory(self):
        return {p.relative_to(self.workspace).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.workspace.rglob("*") if p.is_file()}

    def facts(self):
        return [v.to_dict()["kind"] for v in self.store.events(self.run.run_id)]


class FakeChild:
    def __init__(self, fixture, cap):
        self.fixture, self.cap = fixture, cap
        self.thread = threading.current_thread()
        self._native = self
        self.closed = self._closed = False
        self.exit_code = None
        self.operations = self.admissions = self.stops = 0
        self.on_admit = self.on_result = None
        self.close_failure = False
        self.identity = ({"platform":"windows", "pid":17, "creation_filetime":"123"}
            if sys.platform=="win32" else {"platform":"linux", "pid":17,
                "boot_id":"11111111-1111-1111-1111-111111111111", "start_ticks":"123"})
        cap.native = cap.child = self

    def _admit(self, *, admission_revision, deadline):
        events = self.fixture.store.events(self.fixture.run.run_id)
        admitted = [v.to_dict() for v in events if v.to_dict()["kind"]=="worker_admitted"]
        self.fixture.assertEqual(len(admitted), 1)
        self.fixture.assertEqual(admitted[0]["sequence"], admission_revision)
        self.admissions += 1
        if self.on_admit:
            self.on_admit()
        self.operations += 1

    def _result(self, *, deadline):
        if self.on_result:
            self.on_result()
        return {"passed":True}

    def alive(self):
        return not self.closed

    def close(self):
        self.fixture.assertIs(threading.current_thread(), self.thread)
        self.stops += 1
        if self.close_failure:
            raise RuntimeError("cancellation_requires_intervention")
        self.closed = self._closed = True
        self.exit_code = 0


class SupervisorTests(Fixture, unittest.TestCase):
    @contextmanager
    def fake(self, configure=None):
        children=[]
        def spawn(*, runtime, bootstrap, deadline):
            runtime._consume(bootstrap)
            e._authorize_creation(runtime)
            child=FakeChild(self,runtime);children.append(child)
            if configure:
                configure(child)
            return child
        with mock.patch.object(s.TrainingRunSupervisor,"availability",return_value=s.ProbeAvailability(True,None)), \
                mock.patch.object(e,"_spawn_verified",side_effect=spawn) as creation:
            yield children, creation

    def test_constructor_and_import_are_inert_and_flags_disabled(self):
        import importlib
        with mock.patch.object(os,"open",side_effect=AssertionError("open")), \
                mock.patch.object(stores.TrainingRunStore,"get",side_effect=AssertionError("store")), \
                mock.patch.object(threading.Thread,"start",side_effect=AssertionError("thread")), \
                mock.patch.object(subprocess,"Popen",side_effect=AssertionError("launch")):
            importlib.reload(s)
            controller=s.TrainingRunSupervisor(self.store)
            self.assertIsNone(controller._owner)
        self.assertFalse(s.ProbeAvailability().execution_enabled)
        self.assertFalse(s.ProbeAvailability().can_start_training)
        reader=stores.TrainingRunStore.open(project=self.project_storage)
        self.error("run_store_read_only",lambda:s.TrainingRunSupervisor(reader))
        self.error("invalid_training_run",lambda:s.TrainingRunSupervisor(object()))

    def test_success_exact_eight_facts_and_one_durable_admission(self):
        before_source={p.relative_to(self.dataset):p.read_bytes() for p in self.dataset.rglob("*") if p.is_file()}
        with self.fake() as (children, creation):
            run=self.start()
        self.assertEqual((run.state,run.revision),("SUCCEEDED",8))
        self.assertEqual(self.facts(),["created","launch_claimed","runtime_registered","worker_ready",
            "worker_admitted","progress_updated","execution_terminal","process_exit_observed"])
        self.assertEqual(creation.call_count,1)
        self.assertEqual(children[0].operations,1)
        self.assertTrue(children[0].closed)
        self.assertEqual(run.to_dict()["launch"]["process_exit"]["exit_code"],0)
        self.assertEqual(before_source,{p.relative_to(self.dataset):p.read_bytes() for p in self.dataset.rglob("*") if p.is_file()})
        self.assertEqual(len(run.to_dict()),19)
        reader=stores.TrainingRunStore.open(project=self.project_storage)
        self.assertEqual(reader.get(run.run_id),run)

    def test_stale_preconditions_closed_and_cancelled_never_launch(self):
        with self.fake() as (_,creation):
            self.error("run_conflict",lambda:self.supervisor.start(self.run.run_id,expected_revision=2))
            end=self.supervisor.cancel(self.run.run_id,expected_revision=1)
            self.assertEqual(end.state,"CANCELLED")
            self.error("run_conflict",lambda:self.supervisor.cancel(self.run.run_id,expected_revision=1))
            self.error("run_not_startable",lambda:self.supervisor.start(self.run.run_id,expected_revision=2))
            self.supervisor.close();self.supervisor.close()
            self.error("executor_unavailable",self.start)
            creation.assert_not_called()
        self.assertFalse((self.store._root/".executor.lock").exists())

    def test_sealed_plan_revalidated_twice_and_failure_leaves_created(self):
        with self.fake(), mock.patch.object(builder,"revalidate_training_plan",wraps=builder.revalidate_training_plan) as check:
            self.start()
        self.assertEqual(check.call_count,2)
        self.assertEqual(check.call_args.kwargs,{"root":self.storage})
        self.run=service.create_training_run(self.plan,store=self.store)
        image=self.snapshot.path/self.snapshot.manifest.members[0].image_path
        image.write_bytes(b"corrupt owned fixture")
        with self.fake() as (_,creation):
            self.error("plan_revalidation_failed",self.start)
            creation.assert_not_called()
        self.assertEqual(self.store.get(self.run.run_id).state,"CREATED")

    def test_cancel_wins_claim_cas_zero_launch(self):
        original=stores.TrainingRunStore._claim_launch
        def race(store,*args,**kwargs):
            self.cancel_current()
            return original(store,*args,**kwargs)
        with self.fake() as (_,creation), mock.patch.object(stores.TrainingRunStore,"_claim_launch",race):
            self.error("run_conflict",self.start)
            creation.assert_not_called()
        self.assertEqual(self.store.get(self.run.run_id).state,"CANCELLED")

    def test_cancellation_at_each_pre_admission_fact_never_operates(self):
        for method in ("_claim_launch","_register_runtime","_worker_ready","_admit_worker"):
            with self.subTest(method=method):
                self.run=service.create_training_run(self.plan,store=self.store)
                original=getattr(stores.TrainingRunStore,method)
                def cancel(store,*args,**kwargs):
                    run=original(store,*args,**kwargs)
                    self.cancel_current()
                    return run
                with self.fake() as (children,_), mock.patch.object(stores.TrainingRunStore,method,cancel):
                    run=self.start()
                self.assertEqual(run.state,"CANCELLED")
                self.assertEqual(sum(c.operations for c in children),0)
                self.assertEqual(sum(c.admissions for c in children),0)
                self.assertTrue(all(c.closed for c in children))

    def test_cancel_during_provision_and_creation_has_zero_operations(self):
        provision=runtime._provision
        def cancel_provision(*args,**kwargs):
            result=provision(*args,**kwargs);self.cancel_current();return result
        with self.fake() as (_,creation), mock.patch.object(runtime,"_provision",side_effect=cancel_provision):
            self.assertEqual(self.start().state,"CANCELLED")
            creation.assert_not_called()
        self.run=service.create_training_run(self.plan,store=self.store)
        with self.fake(lambda child:self.cancel_current()) as (children,_):
            self.assertEqual(self.start().state,"CANCELLED")
        self.assertEqual(children[0].operations,0)
        self.assertIsNone(self.store.get(self.run.run_id).to_dict()["launch"]["worker_identity"])
        self.assertNotIn("process_exit_observed",self.facts())

    def test_postadmission_cancel_acceptance_does_not_claim_zero_work(self):
        def configure(child):child.on_admit=self.cancel_current
        with self.fake(configure) as (children,_):
            run=self.start()
        self.assertEqual(run.state,"CANCELLED")
        self.assertEqual(children[0].operations,1)
        self.assertEqual(run.to_dict()["progress"]["completed"],0)
        self.assertTrue(children[0].closed)

    def test_cancel_at_result_progress_and_terminal_cas(self):
        with self.fake(lambda child:setattr(child,"on_result",self.cancel_current)):
            self.assertEqual(self.start().state,"CANCELLED")
        for method,before in (("_progress",False),("_terminal",True)):
            self.run=service.create_training_run(self.plan,store=self.store)
            original=getattr(stores.TrainingRunStore,method);once=[False]
            def race(store,*args,**kwargs):
                if not once[0] and before:
                    once[0]=True;self.cancel_current()
                result=original(store,*args,**kwargs)
                if not once[0]:
                    once[0]=True;self.cancel_current()
                return result
            with self.fake(),mock.patch.object(stores.TrainingRunStore,method,race):
                self.assertEqual(self.start().state,"CANCELLED")

    def test_lost_replies_at_all_seven_facts_do_not_duplicate_launch(self):
        methods=("_claim_launch","_register_runtime","_worker_ready","_admit_worker","_progress","_terminal","_observe_exit")
        for method in methods:
            for committed in (False,True):
                with self.subTest(method=method,committed=committed):
                    self.run=service.create_training_run(self.plan,store=self.store)
                    original=getattr(stores.TrainingRunStore,method);calls=[]
                    def lost(store,*args,**kwargs):
                        calls.append(kwargs["expected_revision"])
                        if len(calls)==1:
                            if committed:original(store,*args,**kwargs)
                            raise d.TrainingRunError("run_store_unavailable")
                        return original(store,*args,**kwargs)
                    with self.fake() as (children,creation),mock.patch.object(stores.TrainingRunStore,method,lost):
                        run=self.start()
                    self.assertEqual((run.state,run.revision),("SUCCEEDED",8))
                    self.assertEqual(creation.call_count,1)
                    self.assertEqual(children[0].operations,1)
                    self.assertEqual(len(calls),1 if committed else 2)

    def test_lost_admission_reply_recovers_original_sequence_but_cancel_blocks_send(self):
        original=stores.TrainingRunStore._admit_worker
        def lost(store,*args,**kwargs):
            original(store,*args,**kwargs);self.cancel_current()
            raise d.TrainingRunError("run_store_unavailable")
        replies=[];mutate=s._mutate
        def observed(*args,**kwargs):
            result=mutate(*args,**kwargs)
            if args[2]=="_admit_worker":replies.append((result[0].revision,result[1]))
            return result
        with self.fake() as (children,_),mock.patch.object(stores.TrainingRunStore,"_admit_worker",lost), \
                mock.patch.object(s,"_mutate",side_effect=observed):
            self.assertEqual(self.start().state,"CANCELLED")
        self.assertEqual(replies,[(6,5)])
        self.assertEqual(children[0].admissions,0)

    def test_inconclusive_readback_has_three_cycles_no_second_worker(self):
        original=stores.TrainingRunStore._admit_worker;get=stores.TrainingRunStore.get
        unreadable=[False];reads=[]
        def lost(store,*args,**kwargs):
            original(store,*args,**kwargs);unreadable[0]=True
            raise d.TrainingRunError("run_store_unavailable")
        def read(store,*args):
            if unreadable[0]:
                reads.append(1)
                raise d.TrainingRunError("run_store_unavailable")
            return get(store,*args)
        with self.fake() as (children,creation),mock.patch.object(stores.TrainingRunStore,"_admit_worker",lost), \
                mock.patch.object(stores.TrainingRunStore,"get",read):
            self.error("run_store_unavailable",self.start)
        self.assertEqual(len(reads),3)
        self.assertEqual(creation.call_count,1)
        self.assertEqual(children[0].operations,0)
        self.assertTrue(children[0].closed)

    def test_provision_after_publication_failure_never_reprovisions_or_spawns(self):
        original=runtime._provision;calls=[]
        def lost(*args,**kwargs):
            calls.append(1);original(*args,**kwargs)
            raise d.TrainingRunError("runtime_conflict")
        with self.fake() as (_,creation),mock.patch.object(runtime,"_provision",side_effect=lost):
            run=self.start()
        self.assertEqual(run.state,"FAILED")
        self.assertEqual(run.to_dict()["error"],{"code":"runtime_conflict"})
        self.assertEqual(calls,[1]);creation.assert_not_called()

    def test_result_timeout_eof_protocol_and_nonzero_never_succeed(self):
        for error,code in ((TimeoutError(),"worker_start_timeout"),(EOFError(),"worker_terminal_missing"),
                           (d.TrainingRunError("worker_protocol_mismatch"),"worker_protocol_mismatch"),
                           (d.TrainingRunError("worker_exit_nonzero"),"worker_exit_nonzero")):
            self.run=service.create_training_run(self.plan,store=self.store)
            def configure(child):child.on_result=lambda:(_ for _ in ()).throw(error)
            with self.fake(configure) as (children,_):run=self.start()
            self.assertEqual(run.state,"FAILED")
            self.assertEqual(run.to_dict()["error"],{"code":code})
            self.assertTrue(children[0].closed)

    def test_startup_identity_deadline_and_protocol_failures_stop_owned_child(self):
        for code,state in (("ownership_unverified","INTERRUPTED"),
                           ("worker_start_timeout","FAILED"),("worker_protocol_mismatch","FAILED")):
            self.run=service.create_training_run(self.plan,store=self.store)
            def configure(child):raise d.TrainingRunError(code)
            with self.fake(configure) as (children,_):run=self.start()
            self.assertEqual(run.state,state)
            self.assertTrue(children[0].closed)
            self.assertEqual(children[0].operations,0)
            self.assertIsNone(run.to_dict()["launch"]["worker_identity"])
            self.assertNotIn("process_exit_observed",self.facts())

    def test_valid_result_with_nonzero_owned_exit_is_failed_and_exit_is_exact(self):
        def configure(child):
            close=child.close
            def nonzero():
                close();child.exit_code=3
            child.close=nonzero
        with self.fake(configure):run=self.start()
        self.assertEqual(run.state,"FAILED")
        self.assertEqual(run.to_dict()["error"],{"code":"worker_exit_nonzero"})
        self.assertEqual(run.to_dict()["launch"]["process_exit"]["exit_code"],3)

    def test_result_before_exit_cannot_publish_success(self):
        barriers=[]
        def configure(child):
            def result():
                self.assertEqual(self.store.get(self.run.run_id).state,"RUNNING")
                self.assertNotIn("execution_terminal",self.facts())
                self.assertIsNone(child.exit_code)
                barriers.append("result")
            child.on_result=result
            close=child.close
            def exit():
                if not child.closed:
                    self.assertNotIn("execution_terminal",self.facts())
                    barriers.append("exit")
                close()
            child.close=exit
        with self.fake(configure):self.assertEqual(self.start().state,"SUCCEEDED")
        self.assertEqual(barriers,["result","exit"])

    def test_lost_cancel_reply_readback_preserves_external_stale_cas(self):
        original=stores.TrainingRunStore.request_cancel;calls=[]
        def lost(store,*args,**kwargs):
            calls.append(1);original(store,*args,**kwargs)
            raise d.TrainingRunError("run_store_unavailable")
        with mock.patch.object(stores.TrainingRunStore,"request_cancel",lost):
            run=self.supervisor.cancel(self.run.run_id,expected_revision=1)
        self.assertEqual((run.state,run.revision),("CANCELLED",2))
        self.assertEqual(calls,[1])
        self.error("run_conflict",lambda:self.supervisor.cancel(run.run_id,expected_revision=1))

    def test_unavailable_launcher_and_passive_reads_never_prepare_or_spawn(self):
        before=self.inventory()
        with mock.patch.object(s.TrainingRunSupervisor,"availability",return_value=s.ProbeAvailability()), \
                mock.patch.object(runtime,"_prepare_lease",side_effect=AssertionError("lease")), \
                mock.patch.object(e,"_spawn_verified",side_effect=AssertionError("spawn")):
            self.error("executor_unavailable",self.start)
            reader=stores.TrainingRunStore.open(project=self.project_storage)
            self.assertEqual(reader.get(self.run.run_id),self.run)
            self.assertEqual(reader.list_runs(),(self.run,))
            self.assertEqual(reader.recovery_view(self.run.run_id)["execution_status"],"not_started")
        self.assertEqual(self.inventory(),before)

    def test_corrupt_history_reconciliation_does_not_initialize_or_repair(self):
        with self.store._session(write=True) as connection:
            connection.execute("UPDATE runs SET projection_sha256=?",("0"*64,));connection.commit()
        before=self.inventory()
        with mock.patch.object(stores.TrainingRunStore,"initialize",side_effect=AssertionError("initialize")), \
                mock.patch.object(runtime,"_prepare_lease",side_effect=AssertionError("lease")):
            self.error("run_record_corrupt",lambda:self.supervisor.reconcile(self.run.run_id,expected_revision=1))
        self.assertEqual(self.inventory(),before)

    def test_failed_cleanup_retains_child_pins_and_lease_until_owner_retry(self):
        with self.fake(lambda child:setattr(child,"close_failure",True)) as (children,_):
            self.error("cancellation_requires_intervention",self.start)
        owner=self.supervisor._owner
        self.assertIs(s._RETAINED_OWNERS[id(owner)],owner)
        self.assertTrue(owner.lease.active)
        self.assertTrue(owner.capability._active)
        self.assertGreater(os.fstat(owner.capability._marker_fd).st_ino,0)
        self.assertEqual(self.store.get(self.run.run_id).state,"INTERRUPTED")
        children[0].close_failure=False
        self.supervisor.close();self.supervisor.close()
        self.assertFalse(owner.lease.active)
        self.assertFalse(owner.capability._active)

    def test_deadline_after_authorization_before_native_actions_releases_owner(self):
        native = __import__('core.trainer.training_launch_' +
            ('windows' if sys.platform == 'win32' else 'linux'), fromlist=['_create'])
        authorized = []; owners = []
        authorize = runtime.VerifiedRuntime._authorize_creation
        deadline = e._deadline

        def authorization(cap):
            authorize(cap)
            authorized.append(cap)
            owners.append(self.supervisor._owner)

        def clock_limit(value):
            if authorized:
                raise TimeoutError('deadline expired after authorization')
            return deadline(value)

        try:
            with mock.patch.object(s.TrainingRunSupervisor, 'availability', return_value=s.ProbeAvailability(True, None)), \
                    mock.patch.object(runtime.VerifiedRuntime, '_authorize_creation', authorization), \
                    mock.patch.object(e, '_deadline', side_effect=clock_limit), \
                    mock.patch.object(native, '_create', wraps=native._create) as boundary, \
                    mock.patch.object(native, '_api' if sys.platform == 'win32' else 'os') as actions:
                actions.side_effect = AssertionError('native actions must not occur')
                if sys.platform != 'win32':
                    actions.pipe2.side_effect = AssertionError('native actions must not occur')
                run = self.start()
            self.assertEqual(boundary.call_count, 1)
            actions.assert_not_called()
            if sys.platform != 'win32': actions.pipe2.assert_not_called()
            self.assertEqual(run.to_dict()['error'], {'code': 'worker_start_timeout'})
            self.assertEqual(run.state, 'FAILED')
            self.assertEqual(len(authorized), 1)
            cap, owner = authorized[0], owners[0]
            self.assertTrue(cap._used); self.assertFalse(cap._pending)
            self.assertIsNone(cap.native); self.assertIsNone(cap.child)
            self.assertFalse(owner.lease.active); self.assertFalse(cap._active)
            self.assertIsNone(owner.lease.prepared.fd)
            self.assertTrue(all(not directory.active for directory in cap._directories))
            self.assertIsNone(self.supervisor._owner)
            self.assertNotIn(id(owner), s._RETAINED_OWNERS)
            with self.assertRaises(OSError): os.fstat(cap._marker_fd)
            self.supervisor.close(); self.supervisor.close()
            other = stores.TrainingRunStore.initialize(project=self.project_storage)
            with runtime._prepare_lease(other) as prepared, prepared.acquire(timeout=0):
                pass
        finally:
            # The fixture's allocation guard proves only retained pins need releasing.
            owner = self.supervisor._owner
            if owner is not None and authorized and authorized[0].native is None:
                owner.stack.close()
                s._RETAINED_OWNERS.pop(id(owner), None)
                self.supervisor._owner = None

    def test_ambiguous_native_attempt_without_child_retains_every_owner_resource(self):
        native = __import__('core.trainer.training_launch_' +
            ('windows' if sys.platform == 'win32' else 'linux'), fromlist=['_create'])
        attempts = []
        def ambiguous(command, deadline, *, runtime, _creation_token=None):
            e._authorize_creation(runtime)
            attempts.append(runtime)
            raise OSError('creation outcome unknown')
        try:
            with mock.patch.object(s.TrainingRunSupervisor, 'availability', return_value=s.ProbeAvailability(True, None)), \
                    mock.patch.object(native, '_create', side_effect=ambiguous):
                self.error('cancellation_requires_intervention', self.start)
            owner = self.supervisor._owner
            self.assertEqual(len(attempts), 1)
            self.assertIs(s._RETAINED_OWNERS[id(owner)], owner)
            self.assertTrue(owner.lease.active); self.assertTrue(owner.capability._active)
            self.assertGreater(os.fstat(owner.capability._marker_fd).st_ino, 0)
            self.assertFalse(e._creation_absent(owner.capability))
            self.assertEqual(self.store.get(self.run.run_id).state, 'INTERRUPTED')
            self.error('cancellation_requires_intervention', self.supervisor.close)
        finally:
            # This mock allocates nothing; only the fixture can discharge that proof.
            owner = self.supervisor._owner
            if owner is not None:
                owner.stack.close()
                s._RETAINED_OWNERS.pop(id(owner), None)
                self.supervisor._owner = None

    def test_late_backend_deadline_releases_pins_and_independent_store_lease(self):
        import types
        native = __import__('core.trainer.training_launch_' +
            ('windows' if sys.platform == 'win32' else 'linux'), fromlist=['_create'])
        create, command = native._create, e._worker_command
        owners = []; calls = []; outcomes = []
        clock = types.SimpleNamespace(monotonic=time.monotonic)
        def backend(argv, deadline, *, runtime, _creation_token=None):
            owners.append(self.supervisor._owner)
            def late_command():
                self.assertTrue(runtime._creation_boundary.attempted)
                self.assertFalse(runtime._creation_boundary.rejected)
                calls.append(1)
                clock.monotonic = lambda: deadline
                return command()
            with mock.patch.object(e, '_worker_command', side_effect=late_command):
                try:
                    return create(argv, deadline, runtime=runtime, _creation_token=_creation_token)
                except TimeoutError as error:
                    outcomes.append(error)
                    raise
        try:
            with mock.patch.object(s.TrainingRunSupervisor, 'availability', return_value=s.ProbeAvailability(True, None)), \
                    mock.patch.object(native, '_create', side_effect=backend), \
                    mock.patch.object(native, 'time', clock), \
                    mock.patch.object(native, '_api' if sys.platform == 'win32' else '_atomic_spawn') as allocation:
                run = self.start()
            allocation.assert_not_called()
            self.assertEqual(calls, [1]); self.assertEqual(len(outcomes), 1)
            self.assertIs(type(outcomes[0]), native._PreallocationDeadline)
            self.assertEqual((run.state, run.to_dict()['error']), ('FAILED', {'code': 'worker_start_timeout'}))
            owner = owners[0]; cap = owner.capability
            self.assertTrue(e._creation_absent(cap))
            self.assertFalse(owner.lease.active); self.assertFalse(cap._active)
            self.assertIsNone(owner.lease.prepared.fd)
            self.assertTrue(all(not v.active for v in cap._directories))
            with self.assertRaises(OSError): os.fstat(cap._marker_fd)
            self.assertNotIn(id(owner), s._RETAINED_OWNERS)
            self.assertIsNone(self.supervisor._owner)
            self.supervisor.close(); self.supervisor.close()
            other = stores.TrainingRunStore.initialize(project=self.project_storage)
            with runtime._prepare_lease(other) as prepared, prepared.acquire(timeout=0): pass
        finally:
            # The fixture blocks allocation, so a failed assertion leaves only pins.
            owner = self.supervisor._owner
            if owner is not None:
                owner.stack.close(); s._RETAINED_OWNERS.pop(id(owner), None)
                self.supervisor._owner = None

    @unittest.skipUnless(sys.platform == "win32", "Windows Job Object startup")
    def test_windows_job_limit_rejection_releases_execution_lease(self):
        from core.trainer import training_launch_windows as native

        try:
            with mock.patch.object(s.TrainingRunSupervisor, "availability",
                                   return_value=s.ProbeAvailability(True, None)), \
                 mock.patch.object(native, "_job_limits",
                                   side_effect=d.TrainingRunError("provider_quota_exceeded")), \
                 mock.patch.object(native, "_api", side_effect=AssertionError("native allocation is forbidden")) as api:
                with self.assertRaises(d.TrainingRunError) as caught:
                    self.start()
            api.assert_not_called()
            self.assertEqual(caught.exception.code, "provider_quota_exceeded")
            self.assertIsNone(self.supervisor._owner)
            with runtime._prepare_lease(self.store) as prepared, prepared.acquire(timeout=0):
                pass
        finally:
            # The injected quota check cannot create a worker.
            owner = self.supervisor._owner
            if owner is not None:
                owner.stack.close()
                s._RETAINED_OWNERS.pop(id(owner), None)
                self.supervisor._owner = None

    def test_generic_timeout_after_allocation_entry_retains_owner_and_rejects_foreign_close(self):
        native = __import__('core.trainer.training_launch_' +
            ('windows' if sys.platform == 'win32' else 'linux'), fromlist=['_create'])
        name = '_pipe_pair' if sys.platform == 'win32' else '_atomic_spawn'
        try:
            with mock.patch.object(s.TrainingRunSupervisor, 'availability', return_value=s.ProbeAvailability(True, None)), \
                    mock.patch.object(native, name, side_effect=TimeoutError('allocation outcome unknown')) as allocation:
                self.error('cancellation_requires_intervention', self.start)
            self.assertEqual(allocation.call_count, 1)
            owner = self.supervisor._owner
            self.assertIs(s._RETAINED_OWNERS[id(owner)], owner)
            self.assertTrue(owner.lease.active); self.assertTrue(owner.capability._active)
            self.assertFalse(e._creation_absent(owner.capability))
            failures = []
            def foreign():
                try: self.supervisor.close()
                except d.TrainingRunError as error: failures.append(error.code)
            with mock.patch.object(s, 'CLOSE_SECONDS', .01):
                thread = threading.Thread(target=foreign); thread.start(); thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(failures, ['cancellation_requires_intervention'])
            self.assertTrue(owner.lease.active)
        finally:
            # The injected allocator creates no child; only fixture cleanup knows that.
            owner = self.supervisor._owner
            if owner is not None:
                owner.stack.close(); s._RETAINED_OWNERS.pop(id(owner), None)
                self.supervisor._owner = None

    def running_fixture(self):
        self.run = service.create_training_run(self.plan, store=self.store)
        with runtime._prepare_lease(self.store) as prepared, prepared.acquire() as lease:
            run = self.store._claim_launch(self.run.run_id, expected_revision=1, nonce=NONCE, controller_id=CONTROLLER)
            binding = runtime._provision(self.store, run.run_id, nonce=NONCE, lease=lease)
            claim = {'nonce': NONCE, 'controller_id': CONTROLLER}
            run = self.store._register_runtime(run.run_id, expected_revision=2,
                runtime_identity=binding.to_dict()['directory_identity'], **claim)
            worker = ({'platform': 'windows', 'pid': 17, 'creation_filetime': '123'} if sys.platform == 'win32'
                else {'platform': 'linux', 'pid': 17, 'boot_id': '11111111-1111-1111-1111-111111111111', 'start_ticks': '123'})
            self.store._worker_ready(run.run_id, expected_revision=3, worker_identity=worker, **claim)
            return self.store._admit_worker(run.run_id, expected_revision=4, worker_identity=worker, **claim)

    def test_cancel_readback_orders_and_later_projection_never_return_pre_event_run(self):
        for before_get in (True, False):
            for terminal in (False, True):
                with self.subTest(before_get=before_get, terminal=terminal):
                    run = self.running_fixture()
                    get, events, cancel = stores.TrainingRunStore.get, stores.TrainingRunStore.events, stores.TrainingRunStore.request_cancel
                    failed = []; raced = []; reads = []
                    def advance():
                        current = cancel(self.store, run.run_id, expected_revision=5)
                        raced.append(current)
                        if terminal:
                            self.store._terminal(run.run_id, expected_revision=6, nonce=NONCE, controller_id=CONTROLLER,
                                worker_identity=current.to_dict()['launch']['worker_identity'], state='CANCELLED')
                    def lost(store, *args, **kwargs):
                        failed.append(kwargs['expected_revision'])
                        raise d.TrainingRunError('run_store_unavailable')
                    def projection(store, *args):
                        if failed:
                            reads.append(1)
                            if before_get and not raced: advance()
                        return get(store, *args)
                    def history(store, *args, **kwargs):
                        if not raced: advance()
                        return events(store, *args, **kwargs)
                    with mock.patch.object(stores.TrainingRunStore, 'request_cancel', lost), \
                            mock.patch.object(stores.TrainingRunStore, 'get', projection), \
                            mock.patch.object(stores.TrainingRunStore, 'events', history), \
                            mock.patch.object(e, '_spawn_verified', side_effect=AssertionError('spawn')), \
                            mock.patch.object(stores.TrainingRunStore, '_admit_worker', side_effect=AssertionError('admit')):
                        recovered = self.supervisor.cancel(run.run_id, expected_revision=5)
                    self.assertEqual((recovered.state, recovered.revision), ('CANCELLED', 7) if terminal else ('CANCEL_REQUESTED', 6))
                    self.assertEqual(failed, [5])
                    self.assertEqual(len(reads), 1 if before_get else 2)
                    self.assertEqual(self.facts().count('cancel_requested'), 1)
                    self.assertEqual(self.facts().count('worker_admitted'), 1)
                    self.error('run_conflict', lambda:self.supervisor.cancel(run.run_id, expected_revision=5))

    def test_torn_readback_exhausts_three_cycles_without_duplicate_cancel(self):
        run = self.running_fixture()
        events, cancel = stores.TrainingRunStore.events, stores.TrainingRunStore.request_cancel
        failed = []; reads = []; histories = []
        def lost(store, *args, **kwargs):
            failed.append(1)
            raise d.TrainingRunError('run_store_unavailable')
        def projection(store, *args):
            if failed: reads.append(1)
            return run
        def history(store, *args, **kwargs):
            if not histories: cancel(store, run.run_id, expected_revision=5)
            histories.append(1)
            return events(store, *args, **kwargs)
        with mock.patch.object(stores.TrainingRunStore, 'request_cancel', lost), \
                mock.patch.object(stores.TrainingRunStore, 'get', projection), \
                mock.patch.object(stores.TrainingRunStore, 'events', history):
            self.error('run_store_unavailable', lambda:self.supervisor.cancel(run.run_id, expected_revision=5))
        self.assertEqual((len(reads), len(histories), len(failed)), (3, 3, 1))
        self.assertEqual(self.facts().count('cancel_requested'), 1)

    def test_concurrent_cancel_thread_only_requests_fact(self):
        caller=[]
        def configure(child):
            def cancel():
                thread=threading.Thread(target=lambda:caller.append(self.cancel_current().state))
                thread.start();thread.join(5);self.assertFalse(thread.is_alive())
            child.on_admit=cancel
        with self.fake(configure) as (children,_):run=self.start()
        self.assertEqual(caller,["CANCEL_REQUESTED"])
        self.assertEqual(run.state,"CANCELLED")
        self.assertIs(children[0].thread,threading.current_thread())

    def test_foreign_close_is_finite_and_owner_performs_shutdown(self):
        results=[]
        def configure(child):
            def request():
                def close():
                    try:self.supervisor.close()
                    except d.TrainingRunError as error:results.append(error.code)
                with mock.patch.object(s,"CLOSE_SECONDS",.01):
                    thread=threading.Thread(target=close);thread.start();thread.join(2)
                self.assertFalse(thread.is_alive())
            child.on_admit=request
        with self.fake(configure):run=self.start()
        self.assertEqual(results,["cancellation_requires_intervention"])
        self.assertEqual(run.state,"CANCELLED")
        self.supervisor.close()

    def test_dead_owner_thread_never_transfers_cleanup_authority(self):
        owner=s._Owner(self.supervisor)
        owner.thread=threading.Thread();owner.running=False;owner.done.set()
        self.supervisor._owner=owner
        try:
            self.error("cancellation_requires_intervention",self.supervisor.close)
            self.assertIs(self.supervisor._owner,owner)
        finally:
            self.supervisor._owner=None  # Synthetic owner has no native resources or lease.

    def test_reconcile_created_terminal_and_missing_lock_never_creates(self):
        before=self.inventory()
        self.assertEqual(self.supervisor.reconcile(self.run.run_id,expected_revision=1).status,"not_started")
        self.assertEqual(self.inventory(),before)
        run=self.store._claim_launch(self.run.run_id,expected_revision=1,nonce=NONCE,controller_id=CONTROLLER)
        before=self.inventory()
        value=self.supervisor.reconcile(run.run_id,expected_revision=run.revision)
        self.assertEqual((value.status,value.code),("requires_intervention","runtime_missing"))
        self.assertEqual(self.inventory(),before)
        run=self.store.request_cancel(run.run_id,expected_revision=run.revision)
        run=self.store._terminal(run.run_id,expected_revision=run.revision,nonce=NONCE,controller_id=CONTROLLER,state="CANCELLED")
        before=self.inventory()
        self.assertEqual(self.supervisor.reconcile(run.run_id,expected_revision=run.revision).status,"terminal")
        self.assertEqual(self.inventory(),before)

    def test_reconcile_busy_is_not_a_claim_of_this_runs_health(self):
        statuses=[]
        def configure(child):
            def inspect():
                run=self.store.get(self.run.run_id)
                statuses.append(s.TrainingRunSupervisor(self.store).reconcile(run.run_id,expected_revision=run.revision).status)
            child.on_admit=inspect
        with self.fake(configure):self.start()
        self.assertEqual(statuses,["busy"])

    def test_reconcile_observation_has_no_signaling_or_durable_mutations(self):
        with runtime._prepare_lease(self.store) as prepared,prepared.acquire() as lease:
            run=self.store._claim_launch(self.run.run_id,expected_revision=1,nonce=NONCE,controller_id=CONTROLLER)
            binding=runtime._provision(self.store,run.run_id,nonce=NONCE,lease=lease)
            run=self.store._register_runtime(run.run_id,expected_revision=run.revision,nonce=NONCE,
                controller_id=CONTROLLER,runtime_identity=binding.to_dict()["directory_identity"])
            worker=({"platform":"windows","pid":17,"creation_filetime":"123"} if sys.platform=="win32"
                else {"platform":"linux","pid":17,"boot_id":"11111111-1111-1111-1111-111111111111","start_ticks":"123"})
            run=self.store._worker_ready(run.run_id,expected_revision=run.revision,nonce=NONCE,
                                        controller_id=CONTROLLER,worker_identity=worker)
        before=self.inventory()
        for alive,status in ((True,"alive_unowned"),(False,"cessation_observed")):
            observer=mock.MagicMock();observer.__enter__.return_value=observer;observer.still_alive.return_value=alive
            with mock.patch.object(process,"verify_live_identity",return_value=observer), \
                    mock.patch.object(stores.TrainingRunStore,"_fact",side_effect=AssertionError("fact")), \
                    mock.patch.object(e,"_spawn_verified",side_effect=AssertionError("spawn")):
                self.assertEqual(self.supervisor.reconcile(run.run_id,expected_revision=run.revision).status,status)
        self.assertEqual(self.inventory(),before)
        with mock.patch.object(process,"verify_live_identity",side_effect=d.TrainingRunError("ownership_unverified")):
            self.assertEqual(self.supervisor.reconcile(run.run_id,expected_revision=run.revision).status,"unverified")
        owner=self.store._root/"data"/run.run_id/"owner.json";owner.write_bytes(b"partial")
        before=self.inventory()
        self.assertEqual(self.supervisor.reconcile(run.run_id,expected_revision=run.revision).code,"runtime_conflict")
        self.assertEqual(self.inventory(),before)


@unittest.skipUnless(sys.platform in ("linux","win32"),"requires supported native Linux or Windows")
class NativeSupervisorTests(Fixture, unittest.TestCase):
    def test_real_success_durable_admission_and_zero_native_exit(self):
        self.assertTrue(self.supervisor.availability().probe_available,"mandatory native probe support unavailable")
        spawn=e._spawn_verified;admissions=[];children=[]
        def observed(**kwargs):
            child=spawn(**kwargs);children.append(child);admit=child._admit
            def barrier(**args):
                current=self.store.get(self.run.run_id)
                self.assertEqual(current.state,"RUNNING")
                event=[v.to_dict() for v in self.store.events(current.run_id) if v.to_dict()["kind"]=="worker_admitted"]
                self.assertEqual(args["admission_revision"],event[0]["sequence"])
                admissions.append(args["admission_revision"])
                return admit(**args)
            child._admit=barrier
            return child
        with mock.patch.object(e,"_spawn_verified",side_effect=observed):run=self.start()
        self.assertEqual((run.state,run.revision),("SUCCEEDED",8))
        self.assertEqual(admissions,[5])
        self.assertTrue(children[0]._closed)
        self.assertEqual(children[0].exit_code,0)
        if sys.platform=="linux":
            with self.assertRaises(OSError):os.fstat(children[0]._native.pidfd)
        else:
            self.assertIsNone(children[0]._native.process)

    def test_real_cancel_before_admission_receives_no_admit_or_probe_result(self):
        original=stores.TrainingRunStore._worker_ready;spawn=e._spawn_verified;children=[]
        def ready(store,*args,**kwargs):
            result=original(store,*args,**kwargs);self.cancel_current();return result
        def observed(**kwargs):
            child=spawn(**kwargs);child._admit=mock.Mock(side_effect=AssertionError("admit after cancellation"))
            children.append(child);return child
        with mock.patch.object(stores.TrainingRunStore,"_worker_ready",ready), \
                mock.patch.object(e,"_spawn_verified",side_effect=observed):run=self.start()
        self.assertEqual(run.state,"CANCELLED")
        self.assertNotIn("worker_admitted",self.facts())
        self.assertTrue(children[0]._closed)
        self.assertIsNotNone(run.to_dict()["launch"]["process_exit"])

    def test_real_postadmission_cancel_requires_owned_cessation(self):
        spawn=e._spawn_verified;children=[]
        def observed(**kwargs):
            child=spawn(**kwargs);admit=child._admit
            def cancel(**args):
                ack=admit(**args);self.cancel_current();return ack
            child._admit=cancel;children.append(child);return child
        with mock.patch.object(e,"_spawn_verified",side_effect=observed):run=self.start()
        self.assertEqual(run.state,"CANCELLED")
        self.assertTrue(children[0]._native.closed)
        self.assertIsNotNone(run.to_dict()["launch"]["process_exit"])

    def test_real_midframe_eof_on_native_pipe_is_not_complete_malformed_payload(self):
        if sys.platform=="win32":
            from core.trainer import training_launch_windows as native
            incoming,endpoint=native._pipe_pair();outgoing=native._Pipe(endpoint)
            try:
                outgoing.write(b"\0\0\0\x08{",time.monotonic()+1);outgoing.close()
                chunk=incoming.read(4096,time.monotonic()+1)
                decoder=protocol.FrameDecoder();self.assertEqual(decoder.feed(chunk),[])
                self.assertEqual(incoming.read(4096,time.monotonic()+1),b"")
                self.error("worker_protocol_mismatch",decoder.eof)
            finally:
                outgoing.close();incoming.close()
        else:
            from core.trainer import training_launch_linux as native
            incoming,outgoing=os.pipe2(os.O_CLOEXEC|os.O_NONBLOCK)
            try:
                os.write(outgoing,b"\0\0\0\x08{");os.close(outgoing);outgoing=None
                native._wait_fd(incoming,1,time.monotonic()+1)
                decoder=protocol.FrameDecoder();self.assertEqual(decoder.feed(os.read(incoming,4096)),[])
                self.assertEqual(os.read(incoming,4096),b"")
                self.error("worker_protocol_mismatch",decoder.eof)
            finally:
                os.close(incoming)
                if outgoing is not None:os.close(outgoing)

    def test_real_controller_death_and_cross_process_lifetime_exclusion(self):
        ready=self.workspace/"controller-ready.json"
        ready.write_bytes(b"")
        command=[sys.executable,"-B",str(Path(__file__).resolve()),"_controller",
            str(self.workspace/"app"),self.project_storage.scope_id,self.run.run_id,str(ready)]
        child=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            creationflags=0x08000000 if sys.platform=="win32" else 0)
        pidfd=os.pidfd_open(child.pid) if sys.platform=="linux" else None
        observer=None
        try:
            deadline=time.monotonic()+15
            while not ready.read_bytes().endswith(b"\n"):
                if child.poll() is not None:
                    self.fail(child.communicate(timeout=2)[1].decode())
                self.assertLess(time.monotonic(),deadline,"controller did not reach native barrier")
                time.sleep(.01)
            identity=json.loads(ready.read_bytes())
            observer=process.verify_live_identity(process.ClaimedIdentity.from_dict(identity))
            self.assertTrue(observer.still_alive())
            current=self.store.get(self.run.run_id)
            self.assertEqual(self.supervisor.reconcile(current.run_id,expected_revision=current.revision).status,"busy")
            competitor=service.create_training_run(self.plan,store=self.store)
            self.error("run_store_busy",lambda:self.supervisor.start(competitor.run_id,expected_revision=1))
            self.assertEqual(self.store.get(competitor.run_id).state,"CREATED")
            if sys.platform=="linux":
                import signal
                signal.pidfd_send_signal(pidfd,signal.SIGKILL)
            else:
                child.terminate()
            child.communicate(timeout=5)
            deadline=time.monotonic()+5
            while observer.still_alive() and time.monotonic()<deadline:time.sleep(.01)
            self.assertFalse(observer.still_alive(),"worker survived native controller containment")
            before=self.inventory()
            current=self.store.get(self.run.run_id)
            value=self.supervisor.reconcile(current.run_id,expected_revision=current.revision)
            self.assertTrue(value.requires_intervention)
            self.assertEqual(self.inventory(),before)
        finally:
            if observer is not None:observer.close()
            if child.poll() is None:
                if pidfd is not None:
                    import signal
                    signal.pidfd_send_signal(pidfd,signal.SIGKILL)
                else:child.terminate()
            child.communicate(timeout=5)
            if pidfd is not None:os.close(pidfd)


def _controller():
    app,scope,run_id,ready=sys.argv[2:]
    project=ApplicationStorage.open(root_override=Path(app)).open_project(scope)
    store=stores.TrainingRunStore.initialize(project=project)
    spawn=e._spawn_verified
    def barrier(**kwargs):
        try:
            child=spawn(**kwargs)
        except BaseException as error:
            print(type(error).__name__+": "+str(error),file=sys.stderr,flush=True)
            raise
        # Ancestor pins deliberately prohibit renames while the runtime is retained.
        Path(ready).write_text(json.dumps(child.identity)+"\n",encoding="utf8")
        if sys.stdin.buffer.read(1)!=b"x":raise RuntimeError("controller fixture closed")
        return child
    with mock.patch.object(e,"_spawn_verified",side_effect=barrier):
        result=s.TrainingRunSupervisor(store).start(run_id,expected_revision=1)
        if result.state!="SUCCEEDED":
            raise AssertionError(result.to_json())


if __name__=="__main__":
    if len(sys.argv)==6 and sys.argv[1]=="_controller":
        _controller()
    else:
        unittest.main()

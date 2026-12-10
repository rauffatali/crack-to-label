"""Performance-path contracts: browsing is never the training authority."""
import os
import time
import threading
import unittest
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from core.trainer import output_inventory as inventory
from core.trainer import output_identity as identity
from core.trainer import snapshot_spec
from core.trainer.readiness import AppOutputLifecycle
from gui.web.backend.api import trainer
from tests.backend.api import test_trainer_inventory_api as fixtures


def _fixture_stuck_batch(*args):
    time.sleep(120)
    raise AssertionError("unresponsive worker should have been stopped")


class DatasetPerformanceTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.TrainerInventoryApiTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.session = self.fixture.session
        self.session.is_loaded = lambda: True
        self.scope = trainer._dataset_scope(self.fixture.root)
        self.root = self.fixture.root
        self.app = FastAPI()
        self.app.include_router(trainer.router)

    def test_legacy_content_rows_are_recoverable_in_serial_parallel_and_http(self):
        import json
        from core.trainer.readiness import content_record_path, approval_manifest_path
        from core.trainer.candidate_parallel import ParallelCandidateIndex
        rel="images/b.png"
        content=content_record_path(self.root,rel)
        manifest=approval_manifest_path(self.root,rel)
        content.write_text(json.dumps({"schema_version":1,"rel_path":rel,
            "annotation_digest":"a"*64,"class_map_digest":"b"*64,"annotation_count":1,
            "box_count":1,"polygon_count":0,"class_count":1,"class_instance_counts":{"crack":1},
            "has_unresolved_review":False,"invalid_labels":[]}),encoding="utf-8")
        before=(content.read_bytes(),manifest.read_bytes())
        owner=ParallelCandidateIndex(max_workers=2,parallel_threshold=1,batch_size=2,first_batch=1)
        self.addCleanup(owner.close)
        result=owner.scan(self.session)
        self.assertEqual(result.items,inventory.build_inventory(self.session).items)
        row=next(row for row in result.items if row["normalized_rel_path"]==rel)
        self.assertEqual(row["reason_code"],"legacy_content_reapproval_required")
        self.assertEqual(row["state"],"requires_adoption")
        self.assertFalse(row["eligible"])
        self.assertEqual((content.read_bytes(),manifest.read_bytes()),before)
        with patch.object(trainer,"get_session",return_value=self.session), TestClient(self.app) as client:
            base=f"/api/trainer/images/{row['image_id']}"
            params={"project_scope":self.scope}
            body={"expected_raw_identity":row["current_raw_identity"]}
            self.assertEqual(client.post(base+"/adoption",json=body,params={"project_scope":"f"*64}).status_code,404)
            a=client.post(base+"/adoption",json=body,params=params)
            self.assertEqual(a.status_code,200,a.text)
            self.assertFalse(a.json()["eligible"])
            a=client.put(base+"/approval",json={**body,"state":"approved_for_training"},params=params)
            self.assertEqual(a.status_code,200,a.text)
            self.assertTrue(a.json()["eligible"])
        updated=owner.scan(self.session)
        self.assertTrue(next(row for row in updated.items if row["normalized_rel_path"]==rel)["eligible"])

    def test_directory_hints_detect_new_member_in_existing_output(self):
        from core.trainer.candidate_index import CandidateIndex
        path = self.root / "images" / "zz-new.png"
        Image.new("RGB", (16, 16)).save(path)
        self.session.images.append("images/zz-new.png")
        def changed(processed, total, row, reused):
            if processed == total:
                self.fixture.write_yolo("images/zz-new.png")
        with self.assertRaises(inventory.InventoryError) as error:
            CandidateIndex().scan(self.session, progress=changed)
        self.assertEqual(error.exception.code, "input_changed")
        self.assertEqual(len(CandidateIndex().scan(self.session).items), 6)

    def test_advisory_missing_file_lookup_reuses_directory_listing(self):
        from core.trainer.candidate_read_context import CandidateReadContext
        context = CandidateReadContext(self.root)
        parent = self.root / "output" / "bbox" / "yolo"
        with patch.object(identity, "_assert_safe_path", wraps=identity._assert_safe_path) as check:
            self.assertFalse(context.existing_file(parent / "missing-0.txt"))
            first = check.call_count
            for i in range(1, 100):
                self.assertFalse(context.existing_file(parent / f"missing-{i}.txt"))
            self.assertEqual(check.call_count, first)
        self.assertTrue(context.existing_file(parent / "b.txt"))
        context.verify_cached_inputs()

    def test_scan_poll_uses_lightweight_binding_and_detects_in_place_changes(self):
        from core.trainer.candidate_index import validate_scan_session
        snapshot = inventory.capture_session_binding(self.session)
        with patch.object(inventory, "capture_session_binding", side_effect=AssertionError("full binding rebuilt")):
            validate_scan_session(self.session, snapshot)
            self.session.images[0] = "images/other.png"
            with self.assertRaises(inventory.DatasetChangedError):
                validate_scan_session(self.session, snapshot)
            self.session.images[0] = snapshot.images[0]
            self.session.labels.append("other")
            with self.assertRaises(inventory.DatasetChangedError):
                validate_scan_session(self.session, snapshot)

    def test_image_read_reuses_digest_and_preserves_exif_dimensions(self):
        from PIL import ImageOps
        from io import BytesIO
        import hashlib
        path = self.root / "images" / "orientation.jpg"
        for orientation in range(1, 9):
            image = Image.new("RGB", (13, 19))
            exif = image.getexif()
            exif[274] = orientation
            image.save(path, exif=exif)
            with Image.open(BytesIO(path.read_bytes())) as reference:
                corrected = ImageOps.exif_transpose(reference).size
            expected_digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.object(identity.hashlib, "sha256", wraps=hashlib.sha256) as hash_image, \
                    patch.object(identity.ImageOps, "exif_transpose", wraps=ImageOps.exif_transpose) as orient:
                result = identity._safe_image(self.root, "images/orientation.jpg", inventory.InventoryReadContext(self.root))
                self.assertEqual(hash_image.call_count, 1)
                self.assertTrue(orient.call_args.kwargs.get("in_place"))
            self.assertEqual(result[1:5], (expected_digest, corrected, orientation, (13, 19)))

    def test_parallel_index_order_identity_reuse_cancel_and_close(self):
        from core.trainer.candidate_index import CandidateIndex, ScanCancelled
        from core.trainer.candidate_parallel import ParallelCandidateIndex
        baseline = CandidateIndex().scan(self.session)
        owner = ParallelCandidateIndex(max_workers=2, parallel_threshold=1, batch_size=2, first_batch=1)
        self.addCleanup(owner.close)
        first = owner.scan(self.session)
        self.assertEqual(first.items, baseline.items)
        self.assertEqual(first.workers, 2)
        second = owner.scan(self.session)
        self.assertEqual(second.items, baseline.items)
        self.assertEqual(second.reused, len(baseline.items))
        cancel = threading.Event()
        def stop(processed, total, row, reused):
            if processed >= 3:
                cancel.set()
        with self.assertRaises(ScanCancelled):
            owner.scan(self.session, force=True, cancel=cancel, progress=stop)
        self.assertEqual(owner.scan(self.session).items, baseline.items)
        self.fixture.write_yolo("images/b.png", "0 0.5 0.5 0.45 0.25\n")
        changed = owner.scan(self.session)
        self.assertEqual(changed.items, CandidateIndex().scan(self.session).items)
        self.assertEqual(changed.reused, len(baseline.items)-1)

    def test_parallel_shared_documents_and_mixed_formats_match_authority(self):
        import json
        import tempfile
        from pathlib import Path
        from core.trainer.candidate_parallel import ParallelCandidateIndex
        from scripts.benchmark_trainer_candidates import build_fixture
        with tempfile.TemporaryDirectory(prefix="ctl-mixed-parallel-") as directory:
            session, formats = build_fixture(Path(directory), 48, resolution=(32,32))
            self.assertEqual(len(formats),5)
            baseline = inventory.build_inventory(session)
            owner = ParallelCandidateIndex(max_workers=2, parallel_threshold=1, batch_size=8, first_batch=5)
            try:
                first = owner.scan(session)
                self.assertEqual(first.items, baseline.items)
                self.assertEqual(first.workers,2)
                again = owner.scan(session)
                self.assertEqual(again.items, baseline.items)
                self.assertEqual(again.reused,47)
                shared = Path(directory)/"output/bbox/coco/annotations.json"
                payload = json.loads(shared.read_text(encoding="utf-8"))
                payload["annotations"][0]["bbox"][2] += 1
                shared.write_text(json.dumps(payload),encoding="utf-8")
                edited = owner.scan(session)
                self.assertEqual(edited.items, inventory.build_inventory(session).items)
                self.assertNotEqual(edited.items, first.items)
                changed = [b["normalized_rel_path"] for a,b in zip(first.items,edited.items) if a!=b]
                self.assertEqual(changed,[payload["images"][0]["file_name"]])
                from multiprocessing import active_children
                pids = {p.pid for slot in owner._slots for p in slot._processes.values()}
                self.assertEqual(len(pids),2)
                owner.close()
                self.assertFalse(pids & {p.pid for p in active_children()})
            finally:
                owner.close()

    def test_worker_context_parses_shared_documents_once_per_scan(self):
        import tempfile
        from pathlib import Path
        from core.trainer.candidate_index import scan_batch
        from core.trainer.candidate_read_context import CandidateReadContext
        from scripts.benchmark_trainer_candidates import build_fixture
        with tempfile.TemporaryDirectory(prefix="ctl-shared-context-") as directory:
            session,_ = build_fixture(Path(directory),40,resolution=(32,32))
            snapshot=inventory.capture_session_binding(session)
            ordered=sorted(enumerate(snapshot.normalized_paths),key=lambda x:x[1])
            context=CandidateReadContext(snapshot.dataset_root)
            first=scan_batch(snapshot,ordered[:20],{},context,check_cancel=lambda:None)
            context.next_batch()
            second=scan_batch(snapshot,ordered[20:],{},context,check_cancel=lambda:None)
            self.assertEqual(context.operation_counts["coco_parses"],1)
            self.assertEqual(context.operation_counts["metadata_parses"],1)
            self.assertEqual(context.operation_counts["approval_parses"],1)
            rows=tuple(row for row,_ in first.rows+second.rows if row is not None)
            self.assertEqual(rows,inventory.build_inventory(session).items)

    def test_parallel_detects_change_to_already_completed_batch(self):
        from core.trainer.candidate_parallel import ParallelCandidateIndex
        owner=ParallelCandidateIndex(max_workers=2,parallel_threshold=1,batch_size=2,first_batch=1)
        self.addCleanup(owner.close)
        original=self.root/"output/bbox/yolo/b.txt"
        before=original.stat()
        def edit(processed,total,row,reused):
            if processed==3:
                self.fixture.write_yolo("images/b.png","0 0.5 0.5 0.45 0.25\n")
                os.utime(original,ns=(before.st_atime_ns,before.st_mtime_ns+2_000_000_000))
        with self.assertRaises(inventory.InventoryError) as changed:
            owner.scan(self.session,progress=edit)
        self.assertEqual(changed.exception.code,"input_changed")
        self.assertEqual(owner.scan(self.session).items,inventory.build_inventory(self.session).items)

    def test_parallel_pool_failure_falls_back_without_replaying_prefix(self):
        from concurrent.futures.process import BrokenProcessPool
        from core.trainer.candidate_parallel import ParallelCandidateIndex
        owner=ParallelCandidateIndex(max_workers=2,parallel_threshold=1,batch_size=2,first_batch=1)
        self.addCleanup(owner.close)
        seen=[]
        with patch.object(owner,"_parallel_batches",side_effect=BrokenProcessPool("fixture failure")):
            result=owner.scan(self.session,progress=lambda i,total,row,reused:seen.append(i))
        self.assertEqual(result.workers,1)
        self.assertEqual(result.items,inventory.build_inventory(self.session).items)
        self.assertEqual(seen,list(range(1,6)))

    def test_worker_count_reserves_cpu_and_memory(self):
        from types import SimpleNamespace
        from core.trainer.candidate_parallel import worker_count
        import psutil
        gib=1024**3
        with patch.object(psutil,"cpu_count",return_value=8), \
                patch.object(psutil,"Process",return_value=SimpleNamespace(cpu_affinity=lambda:list(range(16)))), \
                patch.object(psutil,"virtual_memory",return_value=SimpleNamespace(available=16*gib)):
            self.assertEqual(worker_count(500),4)
            self.assertEqual(worker_count(2000),6)
            self.assertLess(worker_count(2000,shared_bytes=512*1024**2),6)
        with patch.object(psutil,"virtual_memory",return_value=SimpleNamespace(available=2*gib)):
            self.assertEqual(worker_count(10000),1)

    def test_real_parallel_http_progress_cancel_restart_and_no_dataset_writes(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from scripts.benchmark_trainer_candidates import build_fixture
        from core.trainer.candidate_parallel import ParallelCandidateIndex
        from gui.web.backend.services.training_candidate_scan import CandidateScans
        with tempfile.TemporaryDirectory(prefix="ctl-parallel-http-") as directory:
            root=Path(directory)
            session,_=build_fixture(root,144,resolution=(32,32))
            session.is_loaded=lambda:True
            scope=trainer._dataset_scope(root)
            authority=inventory.build_inventory(session)
            def file_manifest():
                return {str(path.relative_to(root)):(path.stat().st_mtime_ns,hashlib.sha256(path.read_bytes()).hexdigest())
                        for path in root.rglob("*") if path.is_file()}
            original=file_manifest()
            owner=CandidateScans()
            owner._index=ParallelCandidateIndex(max_workers=2,parallel_threshold=1,batch_size=16,first_batch=5)
            self.app.state.training_candidate_scans=owner
            try:
                with patch.object(trainer,"get_session",return_value=session), TestClient(self.app) as client:
                    base="/api/trainer/training-candidates/scans"
                    params={"project_scope":scope}
                    start=client.post(base,params=params).json()
                    url=base+"/"+start["scan_id"]
                    cursor=0
                    for _ in range(400):
                        data=client.get(url,params={**params,"after":cursor}).json()
                        self.assertEqual(data["dataset_binding"],start["dataset_binding"])
                        if data["items"]:
                            break
                        self.assertEqual(data["state"],"running",data)
                        time.sleep(.025)
                    self.assertTrue(data["items"])
                    self.assertEqual(data["state"],"running")
                    self.assertLess(data["processed"],144)
                    self.assertEqual(client.delete(url,params=params).status_code,204)
                    self.assertEqual(client.get(url,params=params).json()["state"],"cancelled")
                    next_scan=client.post(base,params=params).json()
                    self.assertNotEqual(start["scan_id"],next_scan["scan_id"])
                    url=base+"/"+next_scan["scan_id"]
                    rows=[]
                    for _ in range(1000):
                        poll=client.get(url,params={**params,"after":len(rows)})
                        self.assertEqual(poll.status_code,200,poll.text)
                        data=poll.json()
                        rows.extend({k:v for k,v in row.items() if k!="readiness_cached"} for row in data["items"])
                        if data["state"]=="complete":
                            break
                        self.assertEqual(data["state"],"running",data)
                        time.sleep(.025)
                    self.assertEqual(data["state"],"complete",data)
                    self.assertEqual(data["workers"],2)
                    self.assertEqual(tuple(rows),authority.items)
                    self.assertEqual(data["processed"],144)
                    self.assertEqual(file_manifest(),original)
            finally:
                owner.close()

    def test_parallel_releases_idle_workers_when_memory_policy_requires_serial(self):
        from core.trainer.candidate_parallel import ParallelCandidateIndex
        owner=ParallelCandidateIndex(parallel_threshold=1,batch_size=2,first_batch=1)
        self.addCleanup(owner.close)
        with patch("core.trainer.candidate_parallel.worker_count",return_value=2):
            first=owner.scan(self.session)
        self.assertEqual(first.workers,2)
        self.assertTrue(owner._slots)
        with patch("core.trainer.candidate_parallel.worker_count",return_value=1):
            second=owner.scan(self.session)
        self.assertEqual(second.workers,1)
        self.assertEqual(second.items,first.items)
        self.assertFalse(owner._slots)

    def test_final_witness_rechecks_directories_after_file_signatures(self):
        from core.trainer.candidate_read_context import CandidateReadContext, verify_batch_witnesses
        context=CandidateReadContext(self.root)
        parent=self.root/"output/bbox/yolo"
        absent=self.root/"output"/"new-annotations"
        self.assertFalse(context.existing_file(absent/"new.txt"))
        context.read_bytes(parent/"b.txt")
        original=inventory.InventoryReadContext._regular_file_signature
        def add_during_file_check(path,info):
            absent.mkdir(exist_ok=True)
            (absent/"new.txt").write_text("0 0.5 0.5 0.25 0.25\n",encoding="utf-8")
            return original(path,info)
        with patch.object(inventory.InventoryReadContext,"_regular_file_signature",side_effect=add_during_file_check):
            with self.assertRaises(inventory.InventoryError) as changed:
                verify_batch_witnesses(self.root,context.directory_witnesses(),context.file_witnesses(),lambda:None)
        self.assertEqual(changed.exception.code,"input_changed")

    def test_parallel_handoff_reports_workers_before_first_batch_returns(self):
        from core.trainer.candidate_parallel import ParallelCandidateIndex
        owner=ParallelCandidateIndex(max_workers=2,parallel_threshold=1,batch_size=2,first_batch=1)
        self.addCleanup(owner.close)
        status=[]
        rows=[]
        result=owner.scan(self.session,progress=lambda i,total,row,reused:rows.append(i),
                          status=lambda phase,workers,checked:status.append((phase,workers,checked,len(rows))))
        self.assertEqual(result.items,inventory.build_inventory(self.session).items)
        self.assertTrue(any(phase=="parallel" and workers==2 and published==1
                            for phase,workers,checked,published in status),status)
        self.assertTrue(any(phase=="finalizing" and checked==5 for phase,workers,checked,published in status))
        self.assertTrue(all(0<=checked<=5 for phase,workers,checked,published in status))

    def test_heavy_candidate_batch_is_bounded_by_observed_member_cost(self):
        from core.trainer.candidate_parallel import adaptive_batch_size
        self.assertLessEqual(adaptive_batch_size(25,25.0,96),4)
        self.assertLessEqual(adaptive_batch_size(25,5.0,96),12)
        self.assertEqual(adaptive_batch_size(25,.2,96),96)
        self.assertEqual(adaptive_batch_size(25,1.0,2),2)

    def test_idle_process_pool_has_bounded_serial_fallback(self):
        from core.trainer.candidate_parallel import ParallelCandidateIndex
        owner=ParallelCandidateIndex(max_workers=2,parallel_threshold=1,batch_size=2,first_batch=1,
                                     worker_idle_seconds=.5)
        self.addCleanup(owner.close)
        seen=[]
        with patch("core.trainer.candidate_parallel._worker_batch", _fixture_stuck_batch):
            result=owner.scan(self.session,progress=lambda i,total,row,reused:seen.append(i))
        self.assertEqual(result.workers,1)
        self.assertEqual(seen,list(range(1,6)))
        self.assertEqual(result.items,inventory.build_inventory(self.session).items)
        self.assertFalse(owner._slots)

    def test_slow_initial_scan_hands_off_before_full_first_page(self):
        from core.trainer.candidate_parallel import ParallelCandidateIndex
        owner=ParallelCandidateIndex(max_workers=2,parallel_threshold=1,batch_size=2,first_batch=4,prefix_seconds=.01)
        self.addCleanup(owner.close)
        original=AppOutputLifecycle.status
        def delayed(service,path,**kwargs):
            time.sleep(.025)
            return original(service,path,**kwargs)
        phases=[]
        with patch.object(AppOutputLifecycle,"status",delayed):
            result=owner.scan(self.session,status=lambda phase,workers,checked:phases.append((phase,checked)))
        self.assertIn(("parallel",1),phases)
        self.assertEqual(result.items,inventory.build_inventory(self.session).items)

    def test_existing_dense_polygon_approval_survives_algorithm_change(self):
        import math
        from tests.core.trainer.test_canonical_ring_performance import brute_reference
        path="images/z.png"
        out=self.root/"output"/"mask"/"yolo"
        out.mkdir(parents=True,exist_ok=True)
        ring=[(.5+.25*math.cos(j*math.tau/900),.5+.2*math.sin(j*math.tau/900)) for j in range(900)]
        (out/"z.txt").write_text("0 "+" ".join(f"{v:.8f}" for point in ring for v in point)+"\n",encoding="utf-8")
        with patch.object(identity,"_canonical_ring",brute_reference):
            old=self.fixture.service.current_identity(path)
            self.fixture.service.adopt(path,expected_raw_identity=old.raw_identity_digest)
            self.fixture.service.approve(path,expected_raw_identity=old.raw_identity_digest,state="approved_for_training")
        actual=self.fixture.service.current_identity(path)
        self.assertEqual(actual,old)
        rows=inventory.build_inventory(self.session).items
        row=next(row for row in rows if row["normalized_rel_path"]==path)
        self.assertTrue(row["eligible"])
        self.assertEqual(row["current_raw_identity"],old.raw_identity_digest)

    def test_inventory_releases_image_buffers_without_changing_proofs(self):
        original = inventory.InventoryReadContext.verify_cached_inputs
        checked = []
        def verify(context):
            checked.extend(item for item in context._file_bytes.values() if item.path.suffix == ".png")
            self.assertTrue(checked)
            self.assertTrue(all(item.value is None for item in checked))
            return original(context)
        with patch.object(inventory.InventoryReadContext, "verify_cached_inputs", verify):
            result = inventory.build_inventory(self.session)
        self.assertEqual(len(result.items), 5)
        self.assertEqual(result.summary["eligible"], 2)

    def test_incremental_index_reuses_rows_and_rechecks_changed_input(self):
        from core.trainer.candidate_index import CandidateIndex
        index = CandidateIndex()
        baseline = inventory.build_inventory(self.session)
        with patch.object(identity, "_safe_image", wraps=identity._safe_image) as read:
            first = index.scan(self.session)
            self.assertEqual(read.call_count, 5)
            self.assertEqual(first.items, baseline.items)
            read.reset_mock()
            again = index.scan(self.session)
            self.assertEqual(read.call_count, 0)
            self.assertEqual(again.items, first.items)
            self.assertEqual(again.reused, 5)
            self.fixture.write_yolo("images/b.png", "0 0.5 0.5 0.45 0.25\n")
            changed = index.scan(self.session)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(changed.reused, 4)
            self.assertEqual(next(row for row in changed.items if row["normalized_rel_path"] == "images/b.png")["state"], "stale")

    def selection(self):
        full = inventory.build_inventory(self.session)
        rows = [r for r in full.items if r["eligible"]]
        return full, [{"stable_image_id":r["stable_image_id"], "current_raw_identity":r["current_raw_identity"],
                       "approval_state":r["approval_state"]} for r in rows]

    def test_selected_spec_same_semantics_without_parsing_other_images(self):
        full, members = self.selection()
        expected = snapshot_spec.create_snapshot_spec(self.session, inventory_token=full.inventory_token,
                    stable_image_ids=[r["stable_image_id"] for r in members])
        with patch.object(identity, "_safe_image", wraps=identity._safe_image) as read:
            actual = snapshot_spec.create_selected_snapshot_spec(self.session, dataset_binding=full.dataset_binding, members=members)
        self.assertEqual(read.call_count, len(members))
        self.assertEqual(actual.spec_id, expected.spec_id)
        self.assertEqual(actual.members, expected.members)
        self.fixture.write_yolo("images/z.png", "0 0.5 0.5 0.6 0.25\n")
        self.assertEqual(snapshot_spec.create_selected_snapshot_spec(self.session,
                         dataset_binding=full.dataset_binding,members=members).spec_id, expected.spec_id)

    def test_selected_spec_rejects_revocation_and_same_size_same_mtime_edit(self):
        full, members = self.selection()
        path = self.root / "output" / "bbox" / "yolo" / "b.txt"
        before = path.stat()
        path.write_text("0 0.5 0.5 0.35 0.25\n", encoding="utf-8")
        os.utime(path, ns=(before.st_atime_ns,before.st_mtime_ns))
        self.assertEqual(path.stat().st_size,before.st_size)
        with self.assertRaises((inventory.InventoryError,snapshot_spec.SnapshotSpecError)):
            snapshot_spec.create_selected_snapshot_spec(self.session,dataset_binding=full.dataset_binding,members=members)
        self.fixture.write_yolo("images/b.png")
        raw = self.fixture.identity("images/b.png")
        self.fixture.service.revoke("images/b.png",expected_raw_identity=raw)
        with self.assertRaises((inventory.InventoryError,snapshot_spec.SnapshotSpecError)):
            snapshot_spec.create_selected_snapshot_spec(self.session,dataset_binding=full.dataset_binding,members=members)

    def test_progressive_scan_is_single_flight_and_cancellable(self):
        from gui.web.backend.services.training_candidate_scan import CandidateScans
        owner = CandidateScans()
        entered, release = threading.Event(),threading.Event()
        orig = AppOutputLifecycle.status
        def delayed(service,path,**kwargs):
            if path=="images/empty.png":
                entered.set()
                release.wait(5)
            return orig(service,path,**kwargs)
        with patch.object(AppOutputLifecycle,"status",delayed):
            try:
                first=owner.start(self.session,self.scope)
                self.assertTrue(entered.wait(5))
                second=owner.start(self.session,self.scope)
                self.assertEqual(first["scan_id"],second["scan_id"])
                partial=owner.read(self.session,self.scope,first["scan_id"],0)
                self.assertEqual(partial["state"],"running")
                self.assertEqual(partial["processed"],1)
                self.assertEqual(len(partial["items"]),1)
                owner.cancel(self.session,self.scope,first["scan_id"])
            finally:
                release.set()
                owner.close()
        self.assertEqual(owner.read(self.session,self.scope,first["scan_id"],0)["state"],"cancelled")

    def test_scan_http_progress_cursor_and_project_binding(self):
        from gui.web.backend.services.training_candidate_scan import CandidateScans
        owner = CandidateScans()
        self.addCleanup(owner.close)
        self.app.state.training_candidate_scans = owner
        base = "/api/trainer/training-candidates/scans"
        params = {"project_scope": self.scope}
        with patch.object(trainer, "get_session", return_value=self.session), TestClient(self.app) as client:
            response = client.post(base, params=params)
            self.assertEqual(response.status_code, 200, response.text)
            start = response.json()
            path = base + "/" + start["scan_id"]
            rows, cursor = [], 0
            for _ in range(100):
                poll = client.get(path, params={**params, "after":cursor})
                self.assertEqual(poll.status_code, 200, poll.text)
                data = poll.json()
                self.assertEqual(data["dataset_binding"],start["dataset_binding"])
                self.assertEqual(data["next_after"],cursor+len(data["items"]))
                rows.extend(data["items"])
                cursor = data["next_after"]
                if data["state"] == "complete":
                    break
                self.assertEqual(data["state"],"running",data)
                time.sleep(.025)
            self.assertEqual(data["state"],"complete")
            self.assertEqual(len(rows),5)
            self.assertEqual(data["processed"],5)
            with patch("gui.web.backend.services.training_candidate_scan.capture_session_binding",
                       side_effect=AssertionError("poll rebuilt the dataset binding")):
                self.assertEqual(client.get(path,params={**params,"after":cursor}).status_code,200)
            self.assertEqual(client.get(path,params={**params,"after":cursor+1}).status_code,422)
            self.assertEqual(client.get(path,params={"project_scope":"0"*64}).status_code,404)
            self.session.app_state = object()
            self.assertEqual(client.get(path,params=params).status_code,409)

    def test_selected_http_materialization_matches_old_spec_and_rejects_wrong_scope(self):
        import tempfile
        from pathlib import Path
        full, members = self.selection()
        body = {"project_scope":self.scope,"dataset_binding":full.dataset_binding,"members":members}
        with tempfile.TemporaryDirectory(prefix="ctl-selected-storage-") as directory:
            app_root=Path(directory)/"app"
            with patch.dict(os.environ, {"CRACK_TO_LABEL_APP_ROOT":str(app_root)}), \
                    patch.object(trainer,"get_session",return_value=self.session), TestClient(self.app) as client:
                spec_path="/api/trainer/selected-snapshot-specifications"
                self.assertEqual(client.post(spec_path,json={**body,"project_scope":"0"*64}).status_code,404)
                self.assertEqual(client.post(spec_path,json={**body,"dataset_binding":"0"*64}).status_code,409)
                result=client.post(spec_path,json=body)
                self.assertEqual(result.status_code,200,result.text)
                spec=result.json()
                expected=snapshot_spec.create_snapshot_spec(self.session,inventory_token=full.inventory_token,
                    stable_image_ids=[r["stable_image_id"] for r in members])
                self.assertEqual(spec["spec_id"],expected.spec_id)
                params={"project_scope":self.scope,"dataset_binding":full.dataset_binding}
                denied=client.post("/api/trainer/snapshots",params={**params,"dataset_binding":"0"*64},json={"spec":spec})
                self.assertEqual(denied.status_code,409,denied.text)
                self.assertFalse(app_root.exists())
                made=client.post("/api/trainer/snapshots",params=params,json={"spec":spec})
                self.assertEqual(made.status_code,201,made.text)
                self.assertEqual(made.headers["x-crack-to-label-project-scope"],self.scope)
                self.assertEqual(made.json()["summary"]["member_count"],2)
                self.assertTrue(made.json()["verified"])

    def test_missing_output_root_is_skipped_and_new_output_is_discovered(self):
        import tempfile
        from types import SimpleNamespace
        from core.trainer.candidate_index import CandidateIndex

        with tempfile.TemporaryDirectory(prefix="ctl-source-only-") as directory:
            from pathlib import Path
            root=Path(directory)
            (root/"images").mkdir()
            paths=[f"images/{i}.png" for i in range(10)]
            for path in paths:
                Image.new("RGB",(16,16)).save(root/path)
            session=SimpleNamespace(dataset_path=root, images=paths, labels=["crack"],
                                    app_state=object(), _lock=threading.RLock())
            index=CandidateIndex()
            with patch.object(inventory,"_has_output_evidence",side_effect=AssertionError("absent root must be skipped")):
                empty=index.scan(session)
            self.assertEqual(empty.items,())
            self.assertEqual(empty.total,10)
            out=root/"output"/"bbox"/"yolo"
            def create_output(processed, total, row, reused):
                if processed == 1:
                    out.mkdir(parents=True)
                    (out/"0.txt").write_text("0 0.5 0.5 0.25 0.25\n",encoding="utf-8")
            with self.assertRaises(inventory.InventoryError) as changed:
                index.scan(session, progress=create_output)
            self.assertEqual(changed.exception.code, "input_changed")
            self.assertEqual(len(index.scan(session).items),1)

    def test_index_refresh_observes_approval_changes_and_force_rechecks(self):
        from core.trainer.candidate_index import CandidateIndex
        index=CandidateIndex()
        index.scan(self.session)
        raw=self.fixture.identity("images/b.png")
        self.fixture.service.revoke("images/b.png",expected_raw_identity=raw)
        with patch.object(identity,"_safe_image",wraps=identity._safe_image) as read:
            revoked=index.scan(self.session)
            self.assertEqual(read.call_count,0)
            row=next(row for row in revoked.items if row["normalized_rel_path"]=="images/b.png")
            self.assertFalse(row["eligible"])
            forced=index.scan(self.session,force=True)
            self.assertEqual(read.call_count,5)
            self.assertEqual(forced.reused,0)
            self.assertEqual(revoked.items,forced.items)

    def test_selected_members_refuse_duplicate_and_physical_alias(self):
        full,members=self.selection()
        with self.assertRaises(snapshot_spec.SnapshotSpecError):
            snapshot_spec.create_selected_snapshot_spec(self.session,dataset_binding=full.dataset_binding,members=[members[0],members[0]])
        try:
            os.link(self.root/"images/b.png",self.root/"images/alias.png")
        except OSError as exc:
            self.skipTest("Hard links unavailable: "+str(exc))
        self.session.images.append("images/alias.png")
        binding=inventory.capture_session_binding(self.session).binding
        with self.assertRaises(inventory.InventoryError) as alias:
            snapshot_spec.create_selected_snapshot_spec(self.session,dataset_binding=binding,members=members)
        self.assertEqual(alias.exception.code,"physical_image_alias")

    def test_cancel_during_final_readback_preserves_no_authority(self):
        from gui.web.backend.services.training_candidate_scan import CandidateScans
        owner=CandidateScans()
        entered,release=threading.Event(),threading.Event()
        original=inventory.InventoryReadContext._read_cached_file_in_verified_parent
        def block(context,path):
            entered.set()
            release.wait(5)
            return original(context,path)
        with patch.object(inventory.InventoryReadContext,"_read_cached_file_in_verified_parent",block):
            try:
                scan=owner.start(self.session,self.scope)
                self.assertTrue(entered.wait(5))
                running=owner.read(self.session,self.scope,scan["scan_id"],0)
                self.assertEqual(running["processed"],5)
                self.assertEqual(running["state"],"running")
                owner.cancel(self.session,self.scope,scan["scan_id"])
            finally:
                release.set()
                owner.close()
        self.assertEqual(owner.read(self.session,self.scope,scan["scan_id"],0)["state"],"cancelled")

    def test_thumbnail_is_scoped_image_only_and_cached(self):
        full, _ = self.selection()
        row = full.items[0]
        params={"project_scope":self.scope,"stable_image_id":row["stable_image_id"],"size":128}
        path=f"/api/trainer/images/{row['image_id']}/thumbnail"
        with patch.object(trainer,"get_session",return_value=self.session), TestClient(self.app) as client:
            from gui.web.backend.services import training_thumbnails
            with patch.object(training_thumbnails,"_encode_thumbnail",wraps=training_thumbnails._encode_thumbnail) as encode:
                first=client.get(path,params=params)
                self.assertEqual(first.status_code,200,first.text[:150])
                self.assertEqual(first.headers["content-type"],"image/jpeg")
                self.assertEqual(client.get(path,params=params).content,first.content)
                self.assertEqual(encode.call_count,1)
            self.assertEqual(client.get(path,params={**params,"project_scope":"0"*64}).status_code,404)
            self.assertEqual(client.get(path,params={**params,"stable_image_id":"0"*64}).status_code,404)


if __name__=="__main__":
    unittest.main()

"""Real supervisor/pidfd/bootstrap/broker tests with a bounded synthetic provider."""

import errno
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

from core.storage import ApplicationStorage
from core.trainer import training_executor as executor
from core.trainer import training_output_broker as outputs
from core.trainer import training_run as domain
from core.trainer import training_run_service as service
from core.trainer import training_run_store as stores
from core.trainer import training_supervisor as supervisors
from core.trainer import training_workspace as workspace
from models.ultralytics.train import dataset_preparation as preparation
from tests.models.ultralytics.train.test_dataset_preparation import PreparationFixture


ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = b"opaque checkpoint golden\x00\xff\n"
STAGED_BLOCK = bytes(range(256)) * 256
STAGED_BLOCKS = 256


class WritableStartupProbeTests(unittest.TestCase):
    def test_child_checks_actual_mount_and_closes_it(self):
        from core.trainer import training_namespace_owner as native

        with patch.object(native, "_create_detached_mount", return_value=42) as create, \
                patch.object(native, "_attach_staging") as attach, \
                patch.object(native.os, "close") as close:
            native._probe_writable_startup_child()
        create.assert_called_once_with()
        attach.assert_called_once_with(42)
        close.assert_called_once_with(42)

    def test_child_closes_mount_on_attachment_denial(self):
        from core.trainer import training_namespace_owner as native

        with patch.object(native, "_create_detached_mount", return_value=42), \
                patch.object(native, "_attach_staging", side_effect=PermissionError(errno.EPERM, "denied")), \
                patch.object(native.os, "close") as close, self.assertRaises(PermissionError):
            native._probe_writable_startup_child()
        close.assert_called_once_with(42)

    def test_parent_requires_successful_bounded_probe(self):
        from core.trainer import training_namespace_owner as native
        from core.trainer import training_linux_containment as policy

        for outcome in (subprocess.CompletedProcess([], 0), subprocess.CompletedProcess([], 1),
                        subprocess.TimeoutExpired("probe", 3), PermissionError(errno.EPERM, "denied")):
            with self.subTest(outcome=type(outcome).__name__), \
                    patch.object(policy, "probe"), \
                    patch.object(executor, "_worker_command", return_value=["python", "-I", "-S", "-B", "-u", "worker"]), \
                    patch.object(subprocess, "run") as run:
                if isinstance(outcome, Exception):
                    run.side_effect = outcome
                else:
                    run.return_value = outcome
                if isinstance(outcome, subprocess.CompletedProcess) and outcome.returncode == 0:
                    native.probe_writable_startup()
                else:
                    with self.assertRaises(policy.ContainmentUnavailable):
                        native.probe_writable_startup()
                args, options = run.call_args
                self.assertEqual(args[0][:6], ["python", "-I", "-S", "-B", "-u", "-c"])
                self.assertEqual(options, {"cwd": "/", "env": {}, "stdin": subprocess.DEVNULL,
                                           "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
                                           "timeout": 3, "check": False})


class NamespaceStartupDiagnosticTests(unittest.TestCase):
    def test_mount_failure_reports_only_stage_class_and_errno(self):
        from core.trainer import training_namespace_owner as native

        error = PermissionError(errno.EPERM, "private diagnostic must not cross IPC")
        with self.assertRaises(PermissionError), native._startup_phase(native._Stage.NAMESPACE_INIT):
            raise error
        encoded = native._startup_error_packet(error)
        self.assertNotIn(b"private", encoded)
        self.assertEqual(len(encoded), 5)
        with self.assertRaises(OSError) as received:
            native._raise_startup_error(encoded, mount=True)
        observed = received.exception
        self.assertEqual(observed.errno, errno.EPERM)
        self.assertEqual(observed.namespace_startup, ("NAMESPACE_INIT", "PermissionError", errno.EPERM))

    def test_invalid_diagnostic_enums_fail_closed(self):
        from core.trainer import training_namespace_owner as native

        for packet in (b"E\xff\x00\x00\x01", b"E\x01\xff\x00\x01"):
            with self.subTest(packet=packet), self.assertRaises(domain.TrainingRunError) as error:
                native._raise_startup_error(packet, mount=True)
            self.assertEqual(error.exception.code, "ownership_unverified")

    def test_mount_diagnostic_requires_expected_credentials_and_no_descriptors(self):
        from contextlib import nullcontext
        from core.trainer import training_namespace_owner as native

        sender = (1, 2, 3)
        packet = native._STARTUP_ERROR.pack(b"E", native._Stage.NAMESPACE_INIT, 1, errno.EPERM)
        for credentials, descriptors in (([], []), ([sender], [9])):
            with self.subTest(credentials=credentials, descriptors=descriptors), \
                    patch.object(native, "_packet", return_value=nullcontext((packet, descriptors, credentials))), \
                    self.assertRaises(domain.TrainingRunError) as error:
                native._receive_mount(None, sender, b"x" * 32)
            self.assertEqual(error.exception.namespace_startup, ("MOUNT_HANDOFF", "TrainingRunError", None))


def _namespace_runner_evidence():
    def observed(path):
        try:
            with open(path, "r", encoding="ascii") as stream:
                value = stream.read(16).strip()
            return int(value) if value.isdecimal() else None
        except (OSError, ValueError):
            return None

    probe = """
import os
try:
    os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNS | os.CLONE_NEWPID)
except OSError as error:
    print(type(error).__name__, error.errno)
except AttributeError:
    print("AttributeError")
else:
    print("ok")
"""
    try:
        result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", probe],
                                capture_output=True, text=True, timeout=3)
        outcome = result.stdout.split()
        valid = (outcome in (["ok"], ["AttributeError"]) or
                 len(outcome) == 2 and outcome[0] in ("PermissionError", "OSError") and outcome[1].isdigit())
        namespace_probe = {"exit": result.returncode, "outcome": outcome if valid else None}
    except (OSError, subprocess.TimeoutExpired):
        namespace_probe = {"outcome": None}
    return {"kernel": os.uname().release, "glibc": os.confstr("CS_GNU_LIBC_VERSION"),
            "python": sys.version.split()[0], "non_root": os.geteuid() != 0,
            "unprivileged_userns_clone": observed("/proc/sys/kernel/unprivileged_userns_clone"),
            "max_user_namespaces": observed("/proc/sys/user/max_user_namespaces"),
            "apparmor_restrict_unprivileged_userns": observed("/proc/sys/kernel/apparmor_restrict_unprivileged_userns"),
            "namespace_probe": namespace_probe}


def write_worker(path, *, mode, sentinel, queue_name=None):
    if mode == "mqueue" and (type(queue_name) is not str or not queue_name.startswith("/ctl-")
            or queue_name.count("/") != 1 or not 5 < len(queue_name) < 100):
        raise ValueError("test-owned queue name required")
    kernel_queue_name = queue_name[1:].encode("ascii") if queue_name is not None else b""
    production = ROOT / "core" / "trainer" / "training_provider_worker.py"
    code = f'''import ctypes as c, errno, hashlib, importlib.util, json, os, sys, time
spec=importlib.util.spec_from_file_location("owned_provider",{str(production)!r})
worker=importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
def execute(request,progress,cancelled,output,*,framework=None):
 if {mode!r} in ("writable-stage","framework-init","missing-output","staged-nonzero","staged-eof","staged-quota","no-checkpoint"):
  from core.trainer.training_namespace_owner import STAGING_PATH
  stage=os.path.join(STAGING_PATH,"framework")
  mount_stat=os.stat(STAGING_PATH)
  fd_stat=os.fstat(5)
  if (mount_stat.st_dev,mount_stat.st_ino)!=(fd_stat.st_dev,fd_stat.st_ino):
   raise RuntimeError("staging path is not the committed native mount")
  with open("/proc/self/status","rb") as stream:
   status=dict(row.split(b":",1) for row in stream.read(65536).splitlines() if b":" in row)
  for field in (b"CapEff",b"CapPrm",b"CapAmb",b"CapBnd"):
   if int(status[field],16)!=0:raise RuntimeError("namespace capability retained")
  if status[b"NoNewPrivs"].strip()!=b"1":raise RuntimeError("no-new-privileges absent")
  for path in ({str(sentinel)!r}, *(os.path.join(request["workspace"]["path"],"inputs",row[0])
                                    for row in request["execution"]["files"])):
   try:fd=os.open(path,os.O_WRONLY)
   except OSError as error:
    if error.errno not in (errno.EACCES,errno.EPERM,errno.EROFS):raise
   else:
    os.close(fd)
    raise RuntimeError("write outside staging was allowed")
  metric=0.125
  if {mode!r}=="staged-quota":
   from core.trainer.training_capacity import PRODUCTION_ROLE_CEILINGS,PRODUCTION_STAGING_BYTES,PRODUCTION_STAGING_INODES
   max_file=PRODUCTION_ROLE_CEILINGS["checkpoint"]
   block=b"Q"*1048576
   charged=0
   names=[]
   for index in range(PRODUCTION_STAGING_BYTES//max_file+1):
    name=os.path.join(STAGING_PATH,"quota-"+str(index))
    with open(name,"xb",buffering=0) as stream:
     names.append(name)
     try:
      for _ in range(max_file//len(block)):
       written=stream.write(block)
       if written!=len(block):raise RuntimeError("unexpected short quota write")
       charged+=written
     except OSError as error:
      if error.errno!=errno.ENOSPC or charged!=PRODUCTION_STAGING_BYTES:raise
      break
   else:raise RuntimeError("native byte limit did not refuse")
   for name in names:os.unlink(name)
   names=[]
   for index in range(PRODUCTION_STAGING_INODES):
    name=os.path.join(STAGING_PATH,"inode-"+str(index))
    try:os.mkdir(name,0o700)
    except OSError as error:
     if error.errno!=errno.ENOSPC or len(names)!=PRODUCTION_STAGING_INODES-1:raise
     break
    names.append(name)
   else:raise RuntimeError("native inode limit did not refuse")
   for name in names:os.rmdir(name)
   metric=256.0
  if {mode!r}=="framework-init":
   import traceback
   try:
    ultralytics,torch,_=framework.initialize()
    from pathlib import Path
    from core.trainer.training_namespace_owner import STAGING_PATH
    from models.ultralytics.train.worker import _sealed_dataset_scan
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset
    root=Path(request["workspace"]["path"])/"inputs"
    data=check_det_dataset(str(root/"data.yaml"),autodownload=False)
    if str(Path(STAGING_PATH).resolve())!=STAGING_PATH:raise RuntimeError("staging path was not stable")
    with _sealed_dataset_scan(cancelled):
     dataset=YOLODataset(img_path=data["train"],data=data,task="detect",cache=False,augment=False)
     if not dataset.labels or not all(Path(row["im_file"]).parent==root for row in dataset.labels):
      raise RuntimeError("no sealed dataset labels")
    model=ultralytics.YOLO(str(Path(ultralytics.__file__).parent/"cfg/models/v8/yolov8n.yaml"),task="detect")
    if model.task!="detect" or model.device.type!="cpu" or torch.cuda.is_available():
     raise RuntimeError("unexpected framework device or task")
    metric=8.42
   except BaseException:
    traceback.print_exc()
    raise
  if {mode!r}!="missing-output":
   os.mkdir(stage,0o700)
   os.mkdir(os.path.join(stage,"weights"),0o700)
   if {mode!r}!="no-checkpoint":
    with open(os.path.join(stage,"weights","last.pt"),"xb") as stream:
     block=bytes(range(256))*256
     for _ in range({STAGED_BLOCKS} if {mode!r}=="writable-stage" else 1):stream.write(block)
   with open(os.path.join(stage,"args.yaml"),"x",encoding="ascii") as stream:stream.write("fixture: true\\n")
   with open(os.path.join(stage,"results.csv"),"x",encoding="ascii") as stream:
    scientific={mode!r} in ("writable-stage","no-checkpoint")
    stream.write("epoch,time,train/box_loss\\n" if scientific else "epoch,loss\\n")
    for index in range(1,request["epochs"]+1):
     time_column=str(index)+"," if scientific else ""
     stream.write(str(index)+","+time_column+str(metric)+"\\n")
  for index in range(1,request["epochs"]+1):progress(index)
  return {{"request_sha256":request["request_sha256"],"completed_epochs":request["epochs"]}}
 api=c.CDLL(None,use_errno=True); api.syscall.restype=c.c_long
 api.open.argtypes=[c.c_char_p,c.c_int,c.c_uint]; api.open.restype=c.c_int
 api.chmod.argtypes=[c.c_char_p,c.c_uint]; api.chmod.restype=c.c_int
 results={{}}
 for name,action in (("write",lambda:api.open(os.fsencode({str(sentinel)!r}),os.O_WRONLY,0)),
  ("chmod",lambda:api.chmod(os.fsencode({str(sentinel)!r}),0o777)),
  ("fork",lambda:api.syscall(57)),("clone",lambda:api.syscall(56,17,0,0,0,0)),
  ("socket",lambda:api.syscall(41,2,1,0)),("memfd",lambda:api.syscall(319,b"escape",0)),
  ("disable_parent_death",lambda:api.prctl(1,0,0,0,0))):
  c.set_errno(0); value=action(); code=c.get_errno()
  if value!=-1 or code not in (errno.EACCES,errno.EPERM):raise RuntimeError("native denial failed: "+name)
  results[name]=code
 if {mode!r}=="timestamp":
  class Timeval(c.Structure):_fields_=[("seconds",c.c_long),("microseconds",c.c_long)]
  times=(Timeval*2)(Timeval(1234567890,0),Timeval(1234567891,0))
  c.set_errno(0)
  value=api.syscall(c.c_long(261),c.c_int(-100),c.c_char_p(os.fsencode({str(sentinel)!r})),c.byref(times))
  code=c.get_errno()
  if value!=-1 or code!=errno.EPERM:raise RuntimeError("raw futimesat was not denied by seccomp")
  results["futimesat"]=code
 if {mode!r}=="mqueue":
  pid=api.syscall(c.c_long(39))
  if pid<=0 or pid!=os.getpid():raise RuntimeError("raw getpid control failed")
  results["getpid"]=pid
  class MQAttr(c.Structure):_fields_=[("values",c.c_long*8)]
  attributes=MQAttr((c.c_long*8)(0,1,1,0,0,0,0,0))
  name=c.c_char_p({kernel_queue_name!r})
  c.set_errno(0)
  value=api.syscall(c.c_long(240),name,c.c_int(os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_NONBLOCK),
                    c.c_uint(0o600),c.byref(attributes))
  code=c.get_errno()
  if value>=0:
   try:
    info=os.fstat(value)
    evidence=json.dumps({{"queue_created_identity":[info.st_dev,info.st_ino]}}).encode()
    output("begin",{{"role":"summary","byte_count":len(evidence),"sha256":hashlib.sha256(evidence).hexdigest()}})
    output("chunk",{{"hex":evidence.hex()}});output("commit",{{}})
   finally:os.close(value)
   raise RuntimeError("restricted worker unexpectedly created its test queue")
  if value!=-1 or code!=errno.EPERM:raise RuntimeError("raw mq_open was not denied by seccomp")
  results["mqueue"]={{"240":code}}
  buffer=c.create_string_buffer(1)
  calls=((241,(name,)),(242,(c.c_int(-1),c.c_char_p(b"x"),c.c_ulong(1),c.c_uint(0),None)),
    (243,(c.c_int(-1),c.byref(buffer),c.c_ulong(1),None,None)),
    (244,(c.c_int(-1),None)),(245,(c.c_int(-1),None,None)))
  for number,arguments in calls:
   c.set_errno(0);value=api.syscall(c.c_long(number),*arguments);code=c.get_errno()
   if value!=-1 or code!=errno.EPERM:raise RuntimeError("raw mqueue syscall was not denied by seccomp")
   results["mqueue"][str(number)]=code
 if {mode!r}=="surface":
  original=c.c_char_p(os.fsencode({str(sentinel)!r})); alias=c.c_char_p(os.fsencode({str(sentinel)+".native-alias"!r}))
  calls=(("truncate",76,(original,c.c_long(0))), ("rename",82,(original,alias)),
   ("link",86,(original,alias)), ("symlink",88,(original,alias)),
   ("mkdir",83,(alias,c.c_uint(0o700))), ("unlink",87,(original,)),
   ("create",2,(alias,c.c_int(os.O_CREAT|os.O_EXCL|os.O_WRONLY),c.c_uint(0o600))),
   ("ioctl",16,(c.c_int(3),c.c_ulong(0),None)),
   ("fcntl",72,(c.c_int(3),c.c_int(0),c.c_int(10))),
   ("pipe",22,(None,)), ("eventfd",284,(c.c_uint(0),)),
   ("epoll",291,(c.c_int(0),)), ("io_uring",425,(c.c_uint(0),None)),
   ("prlimit",302,(c.c_int(0),c.c_int(7),None,None)))
  for name,number,arguments in calls:
   c.set_errno(0);value=api.syscall(c.c_long(number),*arguments);error=c.get_errno()
   if value!=-1 or error!=errno.EPERM:raise RuntimeError("surface denial failed: "+name)
   results[name]=error
  c.set_errno(0);value=api.open(original,os.O_RDONLY,0);error=c.get_errno()
  if value!=-1 or error!=errno.EACCES:raise RuntimeError("Landlock outside read was not denied")
  results["outside_read"]=error
  entry=request["execution"]["files"][0]
  input_path=os.path.join(request["workspace"]["path"],"inputs",entry[0])
  fd=os.open(input_path,os.O_RDONLY)
  try:
   data=os.read(fd,entry[1]+1)
   if len(data)!=entry[1] or hashlib.sha256(data).hexdigest()!=entry[2]:raise RuntimeError("input read control failed")
   c.set_errno(0)
   value=api.syscall(c.c_long(9),None,c.c_ulong(4096),c.c_int(3),c.c_int(1),c.c_int(fd),c.c_long(0))
   if value!=-1 or c.get_errno()!=errno.EPERM:raise RuntimeError("shared writable mmap not denied")
  finally:os.close(fd)
  class Limit(c.Structure):_fields_=[("soft",c.c_ulong), ("hard",c.c_ulong)]
  limits={{}}
  for kind,expected in ((0,(60,61)),(1,(0,0)),(4,(0,0)),(6,(1,1)),(7,(64,64)),(9,(536870912,536870912))):
   limit=Limit();value=api.syscall(c.c_long(97),c.c_int(kind),c.byref(limit))
   if value!=0 or (limit.soft,limit.hard)!=expected:raise RuntimeError("resource bound mismatch")
   limits[str(kind)]=[limit.soft,limit.hard]
  results["limits"]=limits;results["input_read"]=True;results["shared_mmap"]=errno.EPERM
 if {mode!r}=="stall":
  while True:time.sleep(.01)
 if {mode!r} in ("partial","crash"):
  data=b"123"
  output("begin",{{"role":"checkpoint","byte_count":4,"sha256":hashlib.sha256(b"1234").hexdigest()}})
  output("chunk",{{"hex":data.hex()}})
  while True:time.sleep(.01)
 if {mode!r}=="quota":
  data=b"B"*485
  output("begin",{{"role":"checkpoint","byte_count":485,"sha256":hashlib.sha256(data).hexdigest()}})
  output("chunk",{{"hex":data.hex()}});output("commit",{{}})
  output("begin",{{"role":"metrics","byte_count":4,"sha256":hashlib.sha256(b"1234").hexdigest()}})
  raise RuntimeError("quota did not refuse")
 data=json.dumps(results,sort_keys=True,separators=(",",":")).encode()
 output("begin",{{"role":"summary","byte_count":len(data),"sha256":hashlib.sha256(data).hexdigest()}})
 output("chunk",{{"hex":data.hex()}});output("commit",{{}})
 for number in range(1,request["epochs"]+1):progress(number)
 sealed=output("seal",{{}})
 return {{"kind":"ultralytics_train_v1","worker_protocol_version":2,"completed_epochs":request["epochs"],
  "request_sha256":request["request_sha256"],"output_sha256":sealed["output_sha256"]}}
worker._execute=execute
if {mode!r} in ("invalid-staging","privilege-drop-failure"):
 import select
 ready=select.poll();ready.register(3,select.POLLIN)
 if not ready.poll(5000):os._exit(3)
if {mode!r}=="invalid-staging":os.dup2(3,5)
if {mode!r}=="privilege-drop-failure":
 original_cdll=c.CDLL
 def reject_capset(*args,**kwargs):
  library=original_cdll(*args,**kwargs)
  def denied(*unused):
   c.set_errno(errno.EPERM)
   return -1
  library.capset=denied
  return library
 c.CDLL=reject_capset
try:status=worker._main()
except BaseException as error:
 os.write(2,json.dumps({{"type":type(error).__name__,"code":getattr(error,"code",None),
  "reason":getattr(error,"reason",None),"errno":getattr(error,"errno",None)}}).encode());status=2
if {mode!r} in ("eof-stall","staged-eof") and status==0:
 os.close(4)
 while True:time.sleep(.01)
if {mode!r}=="staged-nonzero" and status==0:status=7
os._exit(status)
'''
    path.write_text(code, encoding="utf-8")


def crash_controller(app_root, scope, run_id, request_path, worker_path):
    app = ApplicationStorage.open(root_override=Path(app_root))
    project = app.open_project(scope)
    store = stores.TrainingRunStore.initialize(project=project)
    encoded = json.loads(Path(request_path).read_text())
    request = workspace.ExecutionRequest(encoded["execution"].encode(),
        tuple((name, bytes.fromhex(value)) for name, value in encoded["inputs"]))
    original = outputs.OutputBroker.accept

    def crash(self, payload):
        result = original(self, payload)
        if payload["operation"] == "chunk":
            os._exit(23)
        return result

    with patch.object(executor, "_command_for_runtime", return_value=[sys.executable, "-I", "-S", "-B", "-u", worker_path]), \
            patch.object(outputs.OutputBroker, "accept", crash):
        supervisors.TrainingRunSupervisor(store).start(run_id, expected_revision=1, request=request)
    os._exit(99)


@unittest.skipUnless(sys.platform == "linux", "production native qualification requires Linux PR CI")
class ProviderNativeIntegration(PreparationFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self._prepare_supervisor()

    def _prepare_supervisor(self):
        dataset = preparation.prepare_detection_dataset(self.plan, destination=self.destination)
        inputs = tuple(sorted((*dataset.assets, ("yolov8n.pt", CHECKPOINT))))
        wire = {"schema_version": 1, "kind": domain.PROVIDER_KIND, "plan": self.plan.to_dict(),
            "publication_id": dataset.publication_id, "manifest_sha256": hashlib.sha256(dataset.manifest).hexdigest(),
            "model": {"resource_name": "yolov8n.pt", "checkpoint_input": "yolov8n.pt"},
            "recipe": self.plan.to_dict()["training_config"],
            "files": [[name, len(data), hashlib.sha256(data).hexdigest()] for name, data in inputs]}
        self.request = workspace.ExecutionRequest(domain._canonical(wire), inputs)
        self.store = stores.TrainingRunStore.initialize(project=self.project_storage)
        self.run = service.create_provider_training_run(self.plan, store=self.store, request_sha256=self.request.sha256)
        self.controller = supervisors.TrainingRunSupervisor(self.store)
        self.addCleanup(self.controller.close)
        self.worker = self.workspace / "synthetic-provider.py"

    def command(self, mode, *, queue_name=None):
        write_worker(self.worker, mode=mode, sentinel=self.sentinel, queue_name=queue_name)
        return [sys.executable, "-I", "-S", "-B", "-u", str(self.worker)]

    def start(self):
        return self.controller.start(self.run.run_id, expected_revision=1, request=self.request)

    def workspace_path(self):
        return self.store._root / "work" / self.run.run_id

    def test_genuine_cpu_yolov8n_detection(self):
        self._genuine_cpu_training("yolov8", "detect")

    def test_genuine_cpu_yolov8n_segmentation(self):
        self._genuine_cpu_training("yolov8", "segment")

    def test_genuine_cpu_yolo11n_detection(self):
        self._genuine_cpu_training("yolo11", "detect")

    def test_genuine_cpu_yolo11n_segmentation(self):
        self._genuine_cpu_training("yolo11", "segment")

    def test_genuine_cpu_yolo26n_detection(self):
        self._genuine_cpu_training("yolo26", "detect")

    def test_genuine_cpu_yolo26n_segmentation(self):
        self._genuine_cpu_training("yolo26", "segment")

    def test_genuine_cpu_training_cancel_after_first_epoch(self):
        self._genuine_cpu_training("yolov8", "detect", cancel=True)

    def test_incompatible_local_checkpoint_never_starts_training(self):
        self._genuine_cpu_training("yolov8", "detect", checkpoint_scale="s")

    def test_incompatible_checkpoint_family_never_starts_training(self):
        self._genuine_cpu_training("yolov8", "detect", checkpoint_family="yolo11")

    def test_research_cpu_yolov8n_detection(self):
        self._genuine_cpu_training("yolov8", "detect", research=True)

    def test_genuine_cpu_yolov8l_detection(self):
        self._genuine_cpu_training("yolov8", "detect", scale="l")

    def test_genuine_cpu_yolov8l_segmentation(self):
        self._genuine_cpu_training("yolov8", "segment", scale="l")

    def test_genuine_cpu_yolov8x_detection(self):
        self._genuine_cpu_training("yolov8", "detect", scale="x")

    def test_genuine_cpu_yolov8x_segmentation(self):
        self._genuine_cpu_training("yolov8", "segment", scale="x")

    def test_genuine_cpu_yolo11x_detection(self):
        self._genuine_cpu_training("yolo11", "detect", scale="x")

    def test_genuine_cpu_yolo11x_segmentation(self):
        self._genuine_cpu_training("yolo11", "segment", scale="x")

    def test_genuine_cpu_yolo26x_detection(self):
        self._genuine_cpu_training("yolo26", "detect", scale="x")

    def test_genuine_cpu_yolo26x_segmentation(self):
        self._genuine_cpu_training("yolo26", "segment", scale="x")

    def test_genuine_cpu_yolov8s_detection(self):
        self._genuine_cpu_training("yolov8", "detect", scale="s")

    def test_genuine_cpu_yolov8s_segmentation(self):
        self._genuine_cpu_training("yolov8", "segment", scale="s")

    def test_genuine_cpu_yolo11s_detection(self):
        self._genuine_cpu_training("yolo11", "detect", scale="s")

    def test_genuine_cpu_yolo11s_segmentation(self):
        self._genuine_cpu_training("yolo11", "segment", scale="s")

    def test_genuine_cpu_yolo26s_detection(self):
        self._genuine_cpu_training("yolo26", "detect", scale="s")

    def test_genuine_cpu_yolo26s_segmentation(self):
        self._genuine_cpu_training("yolo26", "segment", scale="s")

    def test_genuine_cpu_yolov8m_detection(self):
        self._genuine_cpu_training("yolov8", "detect", scale="m")

    def test_genuine_cpu_yolov8m_segmentation(self):
        self._genuine_cpu_training("yolov8", "segment", scale="m")

    def test_genuine_cpu_yolo11m_detection(self):
        self._genuine_cpu_training("yolo11", "detect", scale="m")

    def test_genuine_cpu_yolo11m_segmentation(self):
        self._genuine_cpu_training("yolo11", "segment", scale="m")

    def test_genuine_cpu_yolo26m_detection(self):
        self._genuine_cpu_training("yolo26", "detect", scale="m")

    def test_genuine_cpu_yolo26m_segmentation(self):
        self._genuine_cpu_training("yolo26", "segment", scale="m")

    def test_genuine_cpu_yolo11l_detection(self):
        self._genuine_cpu_training("yolo11", "detect", scale="l")

    def test_genuine_cpu_yolo11l_segmentation(self):
        self._genuine_cpu_training("yolo11", "segment", scale="l")

    def test_genuine_cpu_yolo26l_detection(self):
        self._genuine_cpu_training("yolo26", "detect", scale="l")

    def test_genuine_cpu_yolo26l_segmentation(self):
        self._genuine_cpu_training("yolo26", "segment", scale="l")

    def test_pretrained_cpu_yolov8n_detection(self):
        self._genuine_cpu_training("yolov8", "detect", research=True, pretrained=True)

    def test_pretrained_cpu_yolov8n_segmentation(self):
        self._genuine_cpu_training("yolov8", "segment", research=True, pretrained=True)

    def test_pretrained_detection_checkpoint_cannot_admit_segmentation(self):
        self._genuine_cpu_training("yolov8", "segment", research=True, pretrained=True,
                                   checkpoint_task="detect")

    def _genuine_cpu_training(self, family, task, *, scale="n", cancel=False, checkpoint_scale=None,
                              checkpoint_family=None, checkpoint_task=None, research=False, pretrained=False):
        self._genuine_training(family, task, scale=scale, cancel=cancel, checkpoint_scale=checkpoint_scale,
                               checkpoint_family=checkpoint_family, checkpoint_task=checkpoint_task,
                               research=research, pretrained=pretrained)

    def _genuine_training(self, family, task, *, scale="n", cancel=False, checkpoint_scale=None,
                          checkpoint_family=None, checkpoint_task=None, research=False, pretrained=False,
                          accelerator=None, trusted_local=False):
        if os.environ.get("CTL_QUALIFY_REAL_TRAINING") != "1":
            self.skipTest("explicit CPU training qualification")
        from core.trainer import checkpoint_identity, dataset_split_plan, training_plan_builder
        if sys.platform == "win32":
            from core.trainer import training_launch_windows as native
        else:
            from core.trainer import training_launch_linux as native
        from tests.core.trainer.test_training_plan import checkpoint_wire, intent_values
        from PIL import Image, ImageDraw

        private = self.workspace / "qualification"
        private.mkdir()
        suffix = "-seg" if task == "segment" else ""
        checkpoint = private / f"{family}{scale}{suffix}.pt"
        seed_family = checkpoint_family or family
        arch_folder = {"yolov8": "v8", "yolo11": "11", "yolo26": "26"}[seed_family]
        generator = """
import hashlib, json, pathlib, sys
import torch, ultralytics
assert (torch.__version__, ultralytics.__version__) == ("2.8.0+cu126", "8.4.2")
torch.manual_seed(7)
torch.set_num_threads(1)
name, folder, family, scale, suffix, task = sys.argv[1:]
arch = pathlib.Path(ultralytics.__file__).parent / "cfg/models" / folder / f"{family}{suffix}.yaml"
assert arch.is_file()
model = ultralytics.YOLO(str(arch.with_name(f"{family}{scale}{suffix}.yaml")), task=task)
model.save(sys.argv[1])
print(json.dumps({"architecture_sha256": hashlib.sha256(arch.read_bytes()).hexdigest()}))
"""
        env = {key: str(private) for key in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "TMPDIR", "MPLCONFIGDIR")}
        env.update(YOLO_CONFIG_DIR=str(private), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                   CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        if sys.platform == "win32":
            env["SystemRoot"] = os.environ["SystemRoot"]
        if pretrained:
            asset_dir = os.environ.get("CTL_QUALIFICATION_WEIGHTS")
            if not asset_dir:
                self.skipTest("official weights are supplied by the qualification harness")
            pins = {
                "yolov8n.pt": (340060940, 6549796, "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"),
                "yolov8n-seg.pt": (340060887, 7071756, "a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c"),
            }
            asset_name = "yolov8n.pt" if checkpoint_task == "detect" else checkpoint.name
            asset_id, expected_size, expected_sha = pins[asset_name]
            asset = Path(asset_dir) / asset_name
            with asset.open("rb") as stream:
                source = stream.read(expected_size + 1)
            self.assertEqual((len(source), hashlib.sha256(source).hexdigest()), (expected_size, expected_sha))
            checkpoint.write_bytes(source)
            provenance = {"release": "ultralytics/assets/v8.4.0", "asset_id": asset_id}
        else:
            seed = subprocess.run([sys.executable, "-B", "-c", generator, str(checkpoint),
                               arch_folder, seed_family, checkpoint_scale or scale, suffix, task],
                              cwd=private, env=env, capture_output=True, text=True, timeout=60, check=True)
            source = checkpoint.read_bytes()
            provenance = json.loads(seed.stdout.splitlines()[-1])
        sha = hashlib.sha256(source).hexdigest()

        records = []
        for index in range(8):
            name = f"images/qualify-{index}.png"
            image = Image.new("RGB", (96, 96), (12 + index, 25, 30))
            draw = ImageDraw.Draw(image)
            center = 30 + 3 * index
            draw.rectangle((center - 12, 36, center + 12, 60), fill=(240, 240, 240))
            image.save(self.dataset / name)
            if task == "segment":
                self.write_annotation(name, f"0 {center / 96:.12f} 0.5 0.25 0.25\n")
                bbox_path = self.annotation_path(name)
                polygon_path = bbox_path.parents[2] / "mask" / "yolo" / bbox_path.name
                polygon_path.parent.mkdir(parents=True, exist_ok=True)
                left, right = (center - 12) / 96, (center + 12) / 96
                polygon_path.write_text(f"0 {left:.12f} 0.375 {right:.12f} 0.375 "
                                        f"{right:.12f} 0.625 {left:.12f} 0.625\n", encoding="ascii")
                for kind, geometry in (
                    ("bbox", {"bbox_xyxy": [center - 12, 36, center + 12, 60]}),
                    ("polygon", {"polygon": [[center - 12, 36], [center + 12, 36],
                                             [center + 12, 60], [center - 12, 60]]}),
                ):
                    records.append({"image_id": name, "annotation_format": kind, "canonical_label": "crack",
                                    "instance_id": 1, "geometry": geometry, "needs_review": False,
                                    "review_status": "reviewed",
                                    "provenance": {"origin": "manual", "human_modified": True}})
            else:
                self.write_annotation(name, f"0 {center / 96:.12f} 0.5 0.25 0.25\n")
            self.session.images.append(name)
        if records:
            (bbox_path.parents[2] / "METADATA.json").write_text(json.dumps({"annotations": records}), encoding="utf-8")
        for name in self.session.images[-8:]:
            self.approve(name, "approved_for_training")
        snap = self.materialize(self.make_spec(self.session.images[-8:]))
        ids = sorted(member.stable_image_id for member in snap.manifest.members)
        split = dataset_split_plan.create_dataset_split_plan(snap.manifest.snapshot_id,
            {"kind": "explicit", "policy_version": 1, "train_member_ids": ids[:6],
             "validation_member_ids": ids[6:]}, root=self.storage)["split_plan"]
        head = "instance_segment" if task == "segment" else "detect"
        epochs = 3 if research else 2 if cancel else 1
        intent = intent_values(dataset_split_plan.dataset_split_plan_from_dict(split),
                               epochs=epochs, head=head, family=family, scale=scale)
        intent["checkpoint_identity"] = checkpoint_identity.checkpoint_identity_from_dict(checkpoint_wire(len(source), sha))
        self.plan = training_plan_builder.create_training_plan(root=self.storage, **intent)
        prepare = preparation.prepare_segmentation_dataset if task == "segment" else preparation.prepare_detection_dataset
        dataset = prepare(self.plan, destination=self.destination)
        assets = tuple(sorted((*dataset.assets, (checkpoint.name, source))))
        execution = self.request.to_dict()
        execution.update(plan=self.plan.to_dict(), publication_id=dataset.publication_id,
                         manifest_sha256=hashlib.sha256(dataset.manifest).hexdigest(),
                         model={"resource_name": checkpoint.name, "checkpoint_input": checkpoint.name},
                         recipe=self.plan.training_config.to_dict(),
                         files=[[name, len(data), hashlib.sha256(data).hexdigest()] for name, data in assets])
        if accelerator is not None:
            execution.update(schema_version=2, accelerator=accelerator)
            self._set_production_budget(execution, recipe="cpu-smoke-v1")
        if trusted_local:
            from core.trainer.training_trusted_local import PROFILE
            execution.update(schema_version=3, execution_profile=PROFILE)
            self._set_production_budget(execution, recipe="cpu-research-v1" if research else "cpu-smoke-v1")
        self.request = workspace.ExecutionRequest(domain._canonical(execution), assets)
        if trusted_local:
            from models.ultralytics.train.execution_adapter import create_trusted_local_request
            built = create_trusted_local_request(self.plan, project=self.project_storage,
                publication_id=dataset.publication_id, checkpoint=source,
                recipe_profile=execution["recipe_profile"],
                device_uuid=accelerator["device_uuid"] if accelerator else None)
            self.assertEqual((built.encoded, built.inputs), (self.request.encoded, self.request.inputs))
            self.request = built
        if accelerator is None and not trusted_local:
            self.production_request(recipe="cpu-research-v1" if research else "cpu-smoke-v1")
        else:
            self.run = service.create_provider_training_run(self.plan, store=self.store,
                                                           request_sha256=self.request.sha256)
        children, create = [], native._Child
        transfer = []
        aborts = []
        abort = self.controller._abort
        publish = self.controller._publish_retained
        record_progress = stores.TrainingRunStore._progress
        cancel_client = None
        if trusted_local and cancel:
            from fastapi import FastAPI
            from fastapi.testclient import TestClient
            from gui.web.backend.api import trainer
            from gui.web.backend.local_security import install_local_security

            app = FastAPI()
            app.include_router(trainer.router)
            install_local_security(app)
            cancel_client = TestClient(app, base_url="http://127.0.0.1:7878", client=("127.0.0.1", 45000))
            self.enterContext(cancel_client)

        def capture(*args, **kwargs):
            child = create(*args, **kwargs)
            children.append(child)
            return child

        def timed_publish(*args):
            began = time.monotonic()
            result = publish(*args)
            transfer.append(time.monotonic() - began)
            return result

        def record(store, *args, **kwargs):
            current = record_progress(store, *args, **kwargs)
            if store is self.store and cancel and kwargs["progress"].completed == 1:
                if cancel_client is not None:
                    with patch.object(trainer, "get_session", return_value=self.session):
                        response = cancel_client.post(f"/api/trainer/runs/{current.run_id}/cancel", json={
                            "project_scope": self.project_storage.scope_id, "expected_revision": current.revision,
                        })
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()["run"]["state"], "CANCEL_REQUESTED")
                else:
                    self.controller.cancel(current.run_id, expected_revision=current.revision)
            return current

        def capture_abort(owner, error):
            aborts.append((type(error).__name__, str(error)))
            return abort(owner, error)

        began = time.monotonic()
        with patch.object(native, "_Child", side_effect=capture), \
                patch.object(self.controller, "_publish_retained", side_effect=timed_publish), \
                patch.object(self.controller, "_abort", side_effect=capture_abort), \
                patch.object(stores.TrainingRunStore, "_progress", new=record):
            try:
                result = self.start()
            except domain.TrainingRunError as error:
                causes, cause = [], error
                while cause is not None:
                    causes.append((type(cause).__name__, getattr(cause, "code", None),
                                   getattr(cause, "errno", None), getattr(cause, "winerror", None)))
                    cause = cause.__cause__ or cause.__context__
                error.add_note(f"qualification causes={causes!r}; supervisor aborts={aborts!r}")
                raise
        execution_seconds = time.monotonic() - began
        wire = result.to_dict()
        if any(value is not None for value in (checkpoint_scale, checkpoint_family, checkpoint_task)):
            self.assertEqual((result.state, wire["progress"]["completed"]), ("FAILED", 0))
            self.assertEqual(wire["error"]["code"], "provider_preflight_failed")
            self.assertFalse(any((self.workspace_path() / "artifacts").iterdir()))
            self.assertFalse(transfer)
            return
        if cancel:
            self.assertEqual((result.state, wire["progress"]["completed"]), ("CANCELLED", 1))
            self.assertIsNotNone(wire["launch"]["process_exit"])
            self.assertFalse(any((self.workspace_path() / "artifacts").iterdir()))
            self.assertFalse(transfer)
            if accelerator is not None:
                self.assertIn(b"gpu-optimizer-ready", children[0].diagnostic)
            return
        diagnostics = [getattr(child, "diagnostic", b"").decode(errors="replace") for child in children]
        self.assertEqual(result.state, "SUCCEEDED",
                         (wire["error"], wire["progress"], wire["launch"],
                          diagnostics, aborts))
        self.assertEqual(wire["launch"]["process_exit"]["exit_code"], 0)
        self.assertEqual(wire["launch"]["worker_identity"]["platform"],
                         "windows" if sys.platform == "win32" else "linux")
        self.assertEqual(stores.TrainingRunStore.open(project=self.project_storage).get(result.run_id), result)
        if trusted_local:
            from gui.web.backend.services.training_run_reads import read_runs
            scope = self.project_storage.scope_id
            detail = read_runs(scope, run_id=result.run_id)["run"].model_dump()
            self.assertEqual((detail["state"], detail["result"], detail["process_exit"]),
                             ("SUCCEEDED", wire["result"], wire["launch"]["process_exit"]))
            events = read_runs(scope, run_id=result.run_id, events=True)["items"]
            self.assertEqual([event.kind for event in events[-2:]],
                             ["process_exit_observed", "execution_terminal"])
        self.assertEqual(len(transfer), 1)
        for name, content in assets:
            with (self.workspace_path() / "inputs" / name).open("rb") as stream:
                self.assertEqual(hashlib.file_digest(stream, "sha256").digest(), hashlib.sha256(content).digest())
        output = self.workspace_path() / "artifacts"
        trained = (output / "checkpoint.pt").read_bytes()
        self.assertNotEqual(hashlib.sha256(trained).hexdigest(), sha)
        inspect = """
import json, sys, torch
items = [dict(torch.load(path, map_location="cpu", weights_only=False)["model"].named_parameters()) for path in sys.argv[1:]]
initial, trained = items
changed = [key for key, tensor in initial.items() if key in trained and trained[key].shape == tensor.shape
           and not torch.equal(tensor, trained[key])]
assert changed and next(iter(initial)) in changed
replaced = [key for key, tensor in initial.items() if key not in trained or trained[key].shape != tensor.shape]
print(json.dumps({"changed_common_parameter_tensors": len(changed),
                  "replaced_or_reshaped_parameter_tensors": len(replaced)}))
"""
        parameters = subprocess.run([sys.executable, "-B", "-c", inspect, str(checkpoint),
                                     str(output / "checkpoint.pt")],
                                    cwd=private, env=env, capture_output=True, text=True, timeout=60, check=True)
        telemetry = next(line for line in diagnostics[0].splitlines() if line.startswith("training-evidence "))
        measured = json.loads(telemetry.removeprefix("training-evidence "))
        self.assertGreater(measured["optimizer_steps"], 0)
        self.assertEqual(measured["epochs"], epochs)
        if accelerator is not None:
            self.assertEqual(measured["device_uuid"], accelerator["device_uuid"])
            self.assertGreater(measured["cuda_peak_allocated_bytes"], 0)
        if research:
            self.assertEqual((measured["recipe_settings"]["imgsz"], measured["recipe_settings"]["optimizer"]), (160, "AdamW"))
        metrics = [json.loads(row) for row in (output / "metrics.jsonl").read_text().splitlines()]
        if pretrained:
            self.assertTrue(measured["pretrained_backbone_verified"])
            self.assertEqual([row["epoch"] for row in metrics], list(range(1, epochs + 1)))
            for row in metrics:
                self.assertIn("metrics/mAP50(B)", row)
                if task == "segment":
                    self.assertIn("metrics/mAP50(M)", row)
        print(("GENUINE_TRUSTED_LOCAL_TRAINING " if trusted_local else "GENUINE_CPU_TRAINING ") + json.dumps({
            "provenance": provenance, "initial_bytes": len(source), "initial_sha256": sha,
            "target": checkpoint.name, "launch": result.to_dict()["launch"], "seconds": execution_seconds,
            "transfer_and_revocation_seconds": transfer[0],
            "training": measured, "parameters": json.loads(parameters.stdout.splitlines()[-1]),
            "artifacts": {path.name: [path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()]
                          for path in output.iterdir()}, "metrics": metrics,
        }, sort_keys=True), flush=True)

    def production_request(self, *, recipe=None):
        execution = self.request.to_dict()
        self._set_production_budget(execution, recipe=recipe)
        self.request = workspace.ExecutionRequest(domain._canonical(execution), self.request.inputs)
        self.run = service.create_provider_training_run(self.plan, store=self.store, request_sha256=self.request.sha256)

    @staticmethod
    def _set_production_budget(execution, *, recipe):
        from core.trainer.training_capacity import (
            PRODUCTION_ROLE_CEILINGS, PRODUCTION_STAGING_INODES, production_envelope,
        )

        envelope = production_envelope(execution["model"]["resource_name"])
        roles = PRODUCTION_ROLE_CEILINGS | {"checkpoint": envelope.checkpoint}
        if recipe is not None:
            execution["recipe_profile"] = recipe
        execution["artifact_policy"] = {
            "schema_version": 3, "roles": roles,
            "aggregate_bytes": sum(roles.values()), "max_artifacts": 3,
            "required_roles": sorted(PRODUCTION_ROLE_CEILINGS), "checkpoint_selection": "opaque_bytes",
            "binding": {"plan_digest": execution["plan"]["plan_digest"], "publication_id": execution["publication_id"],
                        "manifest_sha256": execution["manifest_sha256"],
                        "checkpoint_sha256": execution["plan"]["checkpoint_identity"]["sha256"]}}
        execution["producer_staging"] = {"schema_version": 1, "capacity_bytes": envelope.staging,
                                         "inode_limit": PRODUCTION_STAGING_INODES}

    def test_production_writable_provider_seals_retained_checkpoint(self):
        from core.trainer.training_namespace_owner import _reserve_executor_slot

        before = tuple(os.readlink(f"/proc/self/ns/{name}") for name in ("user", "mnt", "pid_for_children"))
        sentinel = self.sentinel.read_bytes()
        self.production_request()
        abort = self.controller._abort

        def record_startup(owner, error):
            startup = getattr(error, "namespace_startup", None)
            result = abort(owner, error)
            if startup is not None:
                helper = getattr(owner.namespace, "process", None)
                child = getattr(owner.capability, "child", None)
                print("WRITABLE_PROVIDER_STARTUP", json.dumps({
                    "stage": startup[0], "exception_class": startup[1], "errno": startup[2],
                    "helper_exit": getattr(error, "namespace_helper_exit", getattr(helper, "returncode", None)),
                    "worker_exit": getattr(child, "exit_code", None),
                }, sort_keys=True), flush=True)
            return result

        with patch.object(executor, "_command_for_runtime", return_value=self.command("writable-stage")), \
                patch.object(self.controller, "_abort", side_effect=record_startup):
            result = self.start()
        if result.state != "SUCCEEDED":
            print("WRITABLE_PROVIDER_RUNNER", json.dumps(_namespace_runner_evidence(), sort_keys=True), flush=True)
        self.assertEqual(result.state, "SUCCEEDED")
        observed = stores.TrainingRunStore.open(project=self.project_storage).get(result.run_id)
        self.assertEqual(observed, result)
        self.assertEqual(observed.to_dict()["launch"]["process_exit"]["exit_code"], 0)
        history = [event.to_dict()["kind"] for event in self.store.events(result.run_id)]
        self.assertEqual(history[-2:], ["process_exit_observed", "execution_terminal"])
        self.assertFalse(self.controller.reconcile(result.run_id, expected_revision=result.revision).requires_intervention)
        with _reserve_executor_slot():
            pass
        self.assertEqual(self.sentinel.read_bytes(), sentinel)
        self.assertEqual(tuple(os.readlink(f"/proc/self/ns/{name}") for name in ("user", "mnt", "pid_for_children")), before)
        checkpoint = self.workspace_path() / "artifacts" / "checkpoint.pt"
        self.assertEqual(checkpoint.stat().st_size, len(STAGED_BLOCK) * STAGED_BLOCKS)
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        self.assertEqual(digest, hashlib.sha256(STAGED_BLOCK * STAGED_BLOCKS).hexdigest())
        from gui.web.backend.services import training_run_reads
        with patch.object(training_run_reads, "_store", return_value=self.store):
            historical = training_run_reads.read_results(self.project_storage.scope_id, observed.run_id)
        self.assertEqual(historical["kind"], "historical_training")
        self.assertEqual(historical["schema_version"], 1)
        self.assertEqual(historical["metrics_status"], "available")
        epochs = observed.to_dict()["result"]["completed_epochs"]
        self.assertEqual(historical["final"], {"epoch": epochs, "time": float(epochs), "train/box_loss": 0.125})
        self.assertEqual(historical["output_sha256"], observed.to_dict()["result"]["output_sha256"])
        self.assertEqual({artifact["role"] for artifact in historical["artifacts"]}, {"checkpoint", "summary", "metrics"})
        self.assertIn(digest, training_run_reads.export_results(historical))
        launch = observed.to_dict()["launch"]
        print("PRODUCTION_STAGED_CHECKPOINT " + json.dumps({
            "worker": launch["worker_identity"], "exit_code": launch["process_exit"]["exit_code"],
            "sha256": digest, "byte_count": checkpoint.stat().st_size, "state": observed.state,
        }, sort_keys=True), flush=True)
        from fastapi import HTTPException
        metrics = checkpoint.parent / "metrics.jsonl"
        metrics.write_bytes(metrics.read_bytes().replace(b"0.125", b"0.250"))
        with (
            patch.object(training_run_reads, "_store", return_value=self.store),
            self.assertRaises(HTTPException) as changed,
        ):
            training_run_reads.read_results(self.project_storage.scope_id, observed.run_id)
        self.assertEqual(changed.exception.status_code, 409)

    def test_scientific_success_requires_checkpoints_across_supervisor_and_broker(self):
        from contextlib import nullcontext
        from core.trainer.training_capacity import scientific_roles
        from models.ultralytics.train.execution_adapter import _software_identity
        from models.ultralytics.train import staged_output

        self.production_request()
        execution = self.request.to_dict()
        policy = execution["artifact_policy"]
        roles = scientific_roles(policy["roles"]["checkpoint"])
        policy.update(schema_version=4, checkpoint_selection="framework_roles", roles=roles,
                      aggregate_bytes=sum(roles.values()), max_artifacts=len(roles), required_roles=["metrics", "summary"])
        execution["software"] = _software_identity()
        self.request = workspace.ExecutionRequest(domain._canonical(execution), self.request.inputs)
        for fake_parent_parser in (False, True):
            with self.subTest(fake_parent_parser=fake_parent_parser):
                self.run = service.create_provider_training_run(self.plan, store=self.store,
                                                               request_sha256=self.request.sha256)
                epochs = self.plan.training_config.epochs
                rows = b"".join(domain._canonical({"epoch": i, "time": float(i)}) + b"\n"
                                for i in range(1, epochs + 1))
                staged = staged_output.StagedOutput((), rows, b'{}\n')
                omit_parser = patch.object(staged_output, "open_staged_output", return_value=nullcontext(staged))
                with patch.object(executor, "_command_for_runtime", return_value=self.command("no-checkpoint")), \
                        (omit_parser if fake_parent_parser else nullcontext()):
                    result = self.start().to_dict()
                self.assertEqual(result["launch"]["process_exit"]["exit_code"], 0)
                self.assertEqual(result["state"], "FAILED")
                self.assertEqual(result["error"], {"code": "provider_output_invalid"})
                self.assertIsNone(result["result"])
                journal = self.workspace_path() / "config" / outputs.JOURNAL
                self.assertEqual(journal.exists(), fake_parent_parser)
                if fake_parent_parser:
                    events = [json.loads(row) for row in journal.read_bytes().splitlines()]
                    self.assertNotIn("sealed", [event["event"] for event in events])

    def test_production_writable_provider_framework_initialization(self):
        from core.trainer import training_launch_linux as native
        from core.trainer.training_provider_worker import _framework_site

        if _framework_site() is None:
            self.skipTest("locked framework environment required")
        self.production_request()
        processes, original = [], native._Child

        def capture(*args, **kwargs):
            child = original(*args, **kwargs)
            processes.append(child)
            return child

        with patch.object(executor, "_command_for_runtime", return_value=self.command("framework-init")), \
                patch.object(native, "_Child", side_effect=capture):
            result = self.start()
        self.assertEqual(result.state, "SUCCEEDED",
                         [child.diagnostic.decode("utf-8", "replace") for child in processes])
        self.assertIn(b'"loss":8.42', (self.workspace_path() / "artifacts" / "metrics.jsonl").read_bytes())

    def test_production_writable_provider_missing_output_never_opens_broker(self):
        self.production_request()
        with patch.object(executor, "_command_for_runtime", return_value=self.command("missing-output")):
            result = self.start()
        self.assertEqual(result.state, "FAILED")
        self.assertEqual(result.to_dict()["error"]["code"], "provider_output_invalid")
        self.assertEqual(result.to_dict()["launch"]["process_exit"]["exit_code"], 0)
        self.assertFalse(any((self.workspace_path() / "config").iterdir()))

    def test_production_writable_provider_enforces_native_bytes_and_inodes(self):
        self.production_request()
        with patch.object(executor, "_command_for_runtime", return_value=self.command("staged-quota")):
            result = self.start()
        self.assertEqual(result.state, "SUCCEEDED", result.to_dict()["error"])
        self.assertIn(b'"loss":256.0', (self.workspace_path() / "artifacts" / "metrics.jsonl").read_bytes())

    def test_production_writable_provider_nonzero_never_opens_broker(self):
        self.production_request()
        with patch.object(executor, "_command_for_runtime", return_value=self.command("staged-nonzero")):
            result = self.start()
        self.assertEqual(result.state, "FAILED")
        self.assertEqual(result.to_dict()["launch"]["process_exit"]["exit_code"], 7)
        self.assertFalse(any((self.workspace_path() / "config").iterdir()))

    def test_production_writable_provider_wrong_mount_or_failed_privilege_drop_blocks_admission(self):
        from core.trainer.training_namespace_owner import _reserve_executor_slot

        for mode in ("invalid-staging", "privilege-drop-failure"):
            with self.subTest(mode=mode):
                self.production_request()
                with patch.object(executor, "_command_for_runtime", return_value=self.command(mode)):
                    result = self.start()
                self.assertEqual(result.state, "FAILED")
                self.assertIsNone(result.to_dict()["launch"]["worker_identity"])
                self.assertFalse(any((self.workspace_path() / "config").iterdir()))
                with _reserve_executor_slot():
                    pass

    def test_production_writable_provider_helper_loss_never_opens_broker(self):
        import signal
        from core.trainer import training_launch_linux as native
        from core.trainer.training_namespace_owner import _reserve_executor_slot
        from core.trainer.training_producer_staging import _DisposableResource

        self.production_request()
        original, children = native._Child.verify_worker, []

        def verify(child, claimed):
            original(child, claimed)
            namespace = child.process._owner
            for descriptor in (child.pidfd, namespace.init_pidfd):
                retained = os.dup(descriptor)
                self.addCleanup(os.close, retained)
                children.append(retained)
            signal.pidfd_send_signal(namespace.process.pidfd, signal.SIGKILL)

        with patch.object(executor, "_command_for_runtime", return_value=self.command("writable-stage")), \
                patch.object(native._Child, "verify_worker", verify):
            with self.assertRaises(domain.TrainingRunError) as error:
                self.start()
        self.assertEqual(error.exception.code, "cancellation_requires_intervention")
        self.assertEqual(len(children), 2)
        self.assertTrue(all(_DisposableResource._terminal(fd, 1000) for fd in children))
        observed = self.store.get(self.run.run_id)
        self.assertIn(observed.state, {"FAILED", "INTERRUPTED"})
        self.assertFalse(any((self.workspace_path() / "config").iterdir()))
        with _reserve_executor_slot():
            pass

    def test_production_writable_provider_cancel_after_durable_exit_blocks_publication(self):
        self.production_request()
        observe = self.controller._exit

        def cancel_after_exit(owner, run, code):
            observed = observe(owner, run, code)
            if observed.state == "RUNNING":
                self.controller.cancel(observed.run_id, expected_revision=observed.revision)
            return observed

        with patch.object(executor, "_command_for_runtime", return_value=self.command("writable-stage")), \
                patch.object(self.controller, "_exit", side_effect=cancel_after_exit):
            result = self.start()
        self.assertEqual(result.state, "CANCELLED")
        self.assertEqual(result.to_dict()["launch"]["process_exit"]["exit_code"], 0)
        self.assertFalse(any((self.workspace_path() / "config").iterdir()))

    def test_real_launch_native_denials_broker_seal_and_terminal_readback(self):
        from core.trainer import training_launch_linux as native
        children, original = [], native._Child

        def capture(*args, **kwargs):
            child = original(*args, **kwargs)
            children.append(child)
            return child

        with patch.object(executor, "_command_for_runtime", return_value=self.command("normal")), \
                patch.object(native, "_Child", side_effect=capture):
            run = self.start()
        self.assertEqual(run.state, "SUCCEEDED", [bytes(child.diagnostic).decode("ascii", "replace") for child in children])
        summary = json.loads((self.workspace_path() / "artifacts" / "summary.json").read_bytes())
        self.assertEqual(set(summary), {"write", "chmod", "fork", "clone", "socket", "memfd", "disable_parent_death"})
        self.assertTrue(all(code in (1, 13) for code in summary.values()))
        self.assertTrue(all(child.closed and child.exit_code == 0 for child in children))
        reconciled = self.controller.reconcile(run.run_id, expected_revision=run.revision)
        self.assertEqual(reconciled.status, "terminal")
        runtime_path = self.store._root / "data" / run.run_id
        self.assertEqual({path.name for path in runtime_path.iterdir()}, {"owner.json"})
        print("PRODUCTION_LINUX_SECURITY " + json.dumps({"state": run.state, "native_errno": summary,
            "reconcile": reconciled.status, "owner_inventory": ["owner.json"], "framework_training": False}), flush=True)

    def test_production_native_filesystem_fd_mapping_and_resource_surface(self):
        import stat
        content = self.sentinel.read_bytes()
        before = self.sentinel.stat()
        with patch.object(executor, "_command_for_runtime", return_value=self.command("surface")):
            run = self.start()
        self.assertEqual(run.state, "SUCCEEDED", run.to_dict().get("error"))
        after = self.sentinel.stat()
        self.assertEqual((after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns,
                          stat.S_IMODE(after.st_mode)),
                         (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns,
                          stat.S_IMODE(before.st_mode)))
        self.assertEqual(self.sentinel.read_bytes(), content)
        self.assertFalse(Path(str(self.sentinel) + ".native-alias").exists())
        summary = json.loads((self.workspace_path() / "artifacts" / "summary.json").read_bytes())
        for name in ("truncate", "rename", "link", "symlink", "mkdir", "unlink", "create", "ioctl",
                     "fcntl", "pipe", "eventfd", "epoll", "io_uring", "prlimit", "shared_mmap"):
            self.assertEqual(summary[name], 1, name)
        self.assertEqual(summary["outside_read"], 13)
        self.assertTrue(summary["input_read"])
        print("PRODUCTION_NATIVE_SURFACE " + json.dumps(summary, sort_keys=True), flush=True)

    def test_inheritable_fixture_descriptor_is_absent_from_ready_worker(self):
        from core.trainer import training_launch_linux as native
        observed = []
        original = native._Child.verify_worker
        def verify(child, claimed):
            original(child, claimed)
            descriptors = {int(path.name) for path in Path(f"/proc/{child.process.pid}/fd").iterdir()}
            self.assertEqual(descriptors, {2, 3, 4})
            observed.append(sorted(descriptors))
        fd = os.open(self.sentinel, os.O_RDONLY)
        try:
            os.set_inheritable(fd, True)
            with patch.object(native._Child, "verify_worker", verify), \
                    patch.object(executor, "_command_for_runtime", return_value=self.command("normal")):
                run = self.start()
            self.assertEqual(run.state, "SUCCEEDED")
            self.assertEqual(observed, [[2, 3, 4]])
        finally:
            os.close(fd)

    def test_raw_futimesat_positive_control_then_production_child_denial(self):
        import ctypes as c
        import errno
        import platform
        from core.trainer import training_launch_linux as native

        self.assertEqual(platform.machine(), "x86_64", "raw syscall probe requires the qualified ABI")
        self.assertEqual(c.sizeof(c.c_void_p), 8)

        class Timeval(c.Structure):
            _fields_ = [("seconds", c.c_long), ("microseconds", c.c_long)]

        api = c.CDLL(None, use_errno=True)
        api.syscall.restype = c.c_long
        times = (Timeval * 2)(Timeval(1234567890, 0), Timeval(1234567891, 0))
        original_content = self.sentinel.read_bytes()
        original = self.sentinel.stat()
        c.set_errno(0)
        result = api.syscall(c.c_long(261), c.c_int(-100),
                             c.c_char_p(os.fsencode(self.sentinel)), c.byref(times))
        error = c.get_errno()
        self.assertEqual((result, error), (0, 0), "owned native positive control failed")
        changed = self.sentinel.stat()
        self.assertEqual((changed.st_dev, changed.st_ino), (original.st_dev, original.st_ino))
        self.assertEqual((changed.st_atime_ns, changed.st_mtime_ns),
                         (1234567890 * 10**9, 1234567891 * 10**9))
        os.utime(self.sentinel, ns=(2200000002 * 10**9, 2200000001 * 10**9))
        baseline = self.sentinel.stat()
        children, child_type = [], native._Child

        def capture(*args, **kwargs):
            child = child_type(*args, **kwargs)
            children.append(child)
            return child

        with patch.object(executor, "_command_for_runtime", return_value=self.command("timestamp")), \
                patch.object(native, "_Child", side_effect=capture):
            run = self.start()
        after = self.sentinel.stat()
        self.assertEqual((after.st_dev, after.st_ino, after.st_atime_ns, after.st_mtime_ns, after.st_ctime_ns),
                         (baseline.st_dev, baseline.st_ino, baseline.st_atime_ns,
                          baseline.st_mtime_ns, baseline.st_ctime_ns))
        self.assertEqual(self.sentinel.read_bytes(), original_content)
        self.assertEqual(run.state, "SUCCEEDED",
            [bytes(child.diagnostic).decode("ascii", "replace") for child in children])
        self.assertEqual(len(children), 1)
        self.assertTrue(children[0].closed)
        self.assertEqual(children[0].exit_code, 0)
        root = self.workspace_path()
        self.assertEqual({path.name for path in (root / "artifacts").iterdir()}, {"summary.json"})
        self.assertEqual(list((root / "cache").iterdir()), [])
        self.assertEqual(list((root / "logs").iterdir()), [])
        self.assertEqual({path.name for path in (root / "config").iterdir()}, {outputs.JOURNAL})
        summary = json.loads((root / "artifacts" / "summary.json").read_bytes())
        self.assertEqual(summary["futimesat"], errno.EPERM)
        self.assertEqual(self.controller.reconcile(run.run_id, expected_revision=run.revision).status, "terminal")
        self.assertEqual({path.name for path in (self.store._root / "data" / run.run_id).iterdir()}, {"owner.json"})
        print("PRODUCTION_FUTIMESAT " + json.dumps({"positive_control": "changed-owned-sentinel-times",
            "restricted_errno": summary["futimesat"], "sentinel_unchanged": True,
            "native_children": 1, "native_exit": children[0].exit_code, "native_closed": children[0].closed,
            "state": run.state, "framework_training": False}), flush=True)

    def test_raw_posix_mqueue_syscalls_denied_by_production_child(self):
        import ctypes as c
        import errno
        import platform
        import secrets
        from core.trainer import training_launch_linux as native

        self.assertEqual(platform.machine(), "x86_64", "raw syscall probe requires the qualified ABI")
        self.assertEqual(c.sizeof(c.c_void_p), 8)
        queue_name = "/ctl-" + secrets.token_hex(24)
        # libc removes the public name's leading slash before the Linux syscall.
        kernel_name = c.c_char_p(queue_name[1:].encode("ascii"))
        api = c.CDLL(None, use_errno=True)
        api.syscall.restype = c.c_long

        def open_existing():
            c.set_errno(0)
            value = api.syscall(c.c_long(240), kernel_name, c.c_int(os.O_RDONLY | os.O_NONBLOCK),
                                c.c_uint(0), None)
            return value, c.get_errno()

        value, error = open_existing()
        if value >= 0:
            os.close(value)
            self.fail("unique test queue preexists; no mutation authorized")
        self.assertEqual((value, error), (-1, errno.ENOENT), "queue absence cannot be established")
        children, child_type = [], native._Child
        cleanup = {"queue_created": False, "queue_unlinked": False}

        def verify_absence_or_cleanup_owned():
            self.controller.close()
            self.assertTrue(all(child.closed for child in children), "owned child cessation unproven")
            descriptor, failure = open_existing()
            if descriptor < 0:
                self.assertEqual(failure, errno.ENOENT, "queue absence cannot be verified")
                return
            try:
                evidence_path = self.workspace_path() / "artifacts" / "summary.json"
                self.assertTrue(evidence_path.is_file(), "queue ownership evidence missing; no unlink")
                evidence = json.loads(evidence_path.read_bytes())
                info = os.fstat(descriptor)
                self.assertEqual(evidence.get("queue_created_identity"), [info.st_dev, info.st_ino],
                                 "queue identity unverified; no unlink")
                self.assertEqual(info.st_uid, os.geteuid(), "queue owner unverified; no unlink")
                cleanup["queue_created"] = True
                c.set_errno(0)
                removed = api.syscall(c.c_long(241), kernel_name)
                removal_error = c.get_errno()
                self.assertEqual((removed, removal_error), (0, 0), "owned queue cleanup failed; no retry")
                cleanup["queue_unlinked"] = True
            finally:
                os.close(descriptor)
            self.fail("restricted worker created a test queue; verified-owned cleanup does not make this pass")

        self.addCleanup(verify_absence_or_cleanup_owned)
        content = self.sentinel.read_bytes()
        baseline = self.sentinel.stat()

        def capture(*args, **kwargs):
            child = child_type(*args, **kwargs)
            children.append(child)
            return child

        with patch.object(executor, "_command_for_runtime", return_value=self.command("mqueue", queue_name=queue_name)), \
                patch.object(native, "_Child", side_effect=capture):
            run = self.start()
        self.assertEqual(run.state, "SUCCEEDED",
            [bytes(child.diagnostic).decode("ascii", "replace") for child in children])
        self.assertEqual(len(children), 1)
        self.assertTrue(children[0].closed)
        self.assertEqual(children[0].exit_code, 0)
        summary = json.loads((self.workspace_path() / "artifacts" / "summary.json").read_bytes())
        self.assertEqual(summary["getpid"], children[0].identity["pid"])
        self.assertEqual(summary["mqueue"], {str(number): errno.EPERM for number in range(240, 246)})
        after = self.sentinel.stat()
        self.assertEqual((after.st_dev, after.st_ino, after.st_atime_ns, after.st_mtime_ns, after.st_ctime_ns),
                         (baseline.st_dev, baseline.st_ino, baseline.st_atime_ns,
                          baseline.st_mtime_ns, baseline.st_ctime_ns))
        self.assertEqual(self.sentinel.read_bytes(), content)
        self.assertEqual({path.name for path in (self.workspace_path() / "artifacts").iterdir()}, {"summary.json"})
        self.assertEqual(self.controller.reconcile(run.run_id, expected_revision=run.revision).status, "terminal")
        verify_absence_or_cleanup_owned()
        self.assertEqual(cleanup, {"queue_created": False, "queue_unlinked": False})
        print("PRODUCTION_MQUEUE " + json.dumps({"syscalls": summary["mqueue"], "getpid_control": True,
            "child_closed": children[0].closed, "child_exit": children[0].exit_code,
            "queue_created": False, "queue_unlinked": False, "state": run.state}), flush=True)

    def test_production_487_485_4_refused_before_output_mutation(self):
        import ctypes as c
        api = c.CDLL(None, use_errno=True)
        api.inotify_init1.argtypes, api.inotify_init1.restype = [c.c_int], c.c_int
        api.inotify_add_watch.argtypes, api.inotify_add_watch.restype = [c.c_int, c.c_char_p, c.c_uint32], c.c_int
        actual, accept, observations = outputs.OutputBroker, outputs.OutputBroker.accept, []

        def limited(*args, **kwargs):
            return actual(*args, **kwargs, byte_limit=487)

        def observed(broker, payload):
            if payload["operation"] != "begin" or payload["value"]["byte_count"] != 4:
                return accept(broker, payload)
            watch = api.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
            self.assertGreaterEqual(watch, 0)
            try:
                self.assertGreaterEqual(api.inotify_add_watch(watch, os.fsencode(broker.artifacts.path), 0xfce), 0)
                self.assertEqual(broker.used, 485)
                with self.assertRaises(domain.TrainingRunError) as caught:
                    accept(broker, payload)
                self.assertEqual(caught.exception.code, "provider_quota_exceeded")
                with self.assertRaises(BlockingIOError): os.read(watch, 8192)
                self.assertEqual(broker.used, 485)
                observations.append({"before": 485, "after": 485, "mutation_events": 0})
                raise caught.exception
            finally:
                os.close(watch)

        with patch.object(executor, "_command_for_runtime", return_value=self.command("quota")), \
                patch.object(outputs, "OutputBroker", side_effect=limited), patch.object(actual, "accept", observed):
            run = self.start()
        self.assertEqual(run.state, "FAILED")
        self.assertEqual(run.to_dict()["error"]["code"], "provider_quota_exceeded")
        self.assertEqual(observations, [{"before": 485, "after": 485, "mutation_events": 0}])
        self.assertEqual((self.workspace_path() / "artifacts" / "checkpoint.pt").stat().st_size, 485)
        self.assertTrue(self.controller.reconcile(run.run_id, expected_revision=run.revision).requires_intervention)
        print("PRODUCTION_BROKER_QUOTA " + json.dumps(observations), flush=True)

    def test_noncooperative_native_worker_cancelled_by_existing_owner(self):
        outcomes = []
        with patch.object(executor, "_command_for_runtime", return_value=self.command("stall")):
            thread = threading.Thread(target=lambda: outcomes.append(self.start()))
            thread.start()
            deadline = time.monotonic() + 20
            while self.store.get(self.run.run_id).state != "RUNNING":
                self.assertTrue(thread.is_alive(), outcomes)
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.02)
            current = self.store.get(self.run.run_id)
            self.controller.cancel(current.run_id, expected_revision=current.revision)
            thread.join(8)
            self.assertFalse(thread.is_alive(), "owned native cancellation did not finish")
        self.assertEqual(outcomes[0].state, "CANCELLED")
        self.assertIsNotNone(outcomes[0].to_dict()["launch"]["process_exit"])
        self.assertEqual(list((self.workspace_path() / "artifacts").iterdir()), [])
        self.assertTrue(self.controller.reconcile(self.run.run_id, expected_revision=outcomes[0].revision).requires_intervention)

    def test_native_provider_cancel_after_protocol_eof_while_waiting_for_exit(self):
        self._cancel_after_eof("eof-stall")

    def test_production_writable_provider_cancel_after_protocol_eof(self):
        self.production_request()
        self._cancel_after_eof("staged-eof")
        self.assertFalse(any((self.workspace_path() / "config").iterdir()))

    def _cancel_after_eof(self, mode):
        outcomes = []
        with patch.object(executor, "_command_for_runtime", return_value=self.command(mode)):
            thread = threading.Thread(target=lambda: outcomes.append(self.start()))
            thread.start()
            deadline = time.monotonic() + 20
            try:
                while True:
                    current = self.store.get(self.run.run_id)
                    wire = current.to_dict()
                    if current.state == "RUNNING" and wire["progress"]["completed"] == wire["progress"]["total"]:
                        pid = wire["launch"]["worker_identity"]["pid"]
                        if not os.path.lexists(f"/proc/{pid}/fd/4"):
                            break
                    self.assertTrue(thread.is_alive(), outcomes)
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.02)
                self.assertIsNone(wire["launch"]["process_exit"])
                self.assertTrue(thread.is_alive())
            finally:
                current = self.store.get(self.run.run_id)
                if current.state not in domain.TERMINAL | {"CANCEL_REQUESTED"}:
                    self.controller.cancel(current.run_id, expected_revision=current.revision)
                thread.join(8)
                self.assertFalse(thread.is_alive(), "cancellation stalled after worker protocol EOF")
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(outcomes[0].state, "CANCELLED")
        self.assertIsNotNone(outcomes[0].to_dict()["launch"]["process_exit"])
        self.assertIsNone(outcomes[0].to_dict()["result"])

    def test_actual_broker_crash_retains_owned_bytes_and_quarantines_restart(self):
        command = self.command("crash")
        encoded = self.workspace / "request-fixture.json"
        encoded.write_text(json.dumps({"execution": self.request.encoded.decode(),
            "inputs": [[name, data.hex()] for name, data in self.request.inputs]}))
        script = self.workspace / "crash-controller.py"
        script.write_text("import sys\nsys.path.insert(0," + repr(str(ROOT)) + ")\n"
            "from tests.core.trainer.test_provider_native_integration import crash_controller\n"
            "crash_controller(*sys.argv[1:])\n")
        result = subprocess.run([sys.executable, "-B", str(script), str(self.workspace / "app"),
            self.project_storage.scope_id, self.run.run_id, str(encoded), str(self.worker)],
            capture_output=True, timeout=30, env={})
        self.assertEqual(result.returncode, 23, result.stderr.decode("utf-8", "replace")[-2000:])
        run = self.store.get(self.run.run_id)
        self.assertEqual(run.state, "RUNNING")
        reconciliation = self.controller.reconcile(run.run_id, expected_revision=run.revision)
        self.assertTrue(reconciliation.requires_intervention)
        artifacts = list((self.workspace_path() / "artifacts").iterdir())
        self.assertEqual(len(artifacts), 1)
        self.assertTrue(artifacts[0].name.startswith(".broker-"))
        self.assertEqual(artifacts[0].read_bytes(), b"123")
        print("PRODUCTION_BROKER_CRASH " + json.dumps({"controller_exit": 23, "retained_bytes": 3,
            "run_state": run.state, "reconcile": reconciliation.status, "automatic_recovery": False}), flush=True)

    def test_authenticated_broker_rejects_replay_paths_roles_and_foreign_thread_before_mutation(self):
        original, checked = outputs.OutputBroker.accept, []

        def guarded(broker, payload):
            if not checked:
                before = broker.workspace.output_digest()
                variants = [
                    {**payload, "transaction": 0},
                    {**payload, "transaction": 2},
                    {**payload, "value": {**payload["value"], "role": "../outside"}},
                    {**payload, "value": {**payload["value"], "role": "a/b/c/d/e"}},
                    {**payload, "value": {**payload["value"], "role": []}},
                    {**payload, "value": {**payload["value"], "path": "../outside"}},
                    {**payload, "value": {**payload["value"], "byte_count": True}},
                    {**payload, "value": {**payload["value"], "byte_count": 16385}},
                ]
                for invalid in variants:
                    with self.assertRaises(domain.TrainingRunError): original(broker, invalid)
                    self.assertEqual(broker.workspace.output_digest(), before)
                    self.assertEqual((broker.used, broker.reserved, broker.sequence), (0, 0, 0))
                errors = []
                def foreign():
                    try: original(broker, payload)
                    except domain.TrainingRunError as error: errors.append(error.code)
                producers = [threading.Thread(target=foreign) for _ in range(2)]
                for thread in producers: thread.start()
                for thread in producers: thread.join(2); self.assertFalse(thread.is_alive())
                self.assertEqual(errors, ["run_conflict", "run_conflict"])
                self.assertEqual(broker.workspace.output_digest(), before)
                checked.append(True)
            return original(broker, payload)

        with patch.object(executor, "_command_for_runtime", return_value=self.command("normal")), \
                patch.object(outputs.OutputBroker, "accept", guarded):
            run = self.start()
        self.assertEqual(run.state, "SUCCEEDED")
        self.assertEqual(checked, [True])

    def test_foreign_symlink_quarantines_without_publication(self):
        self.assert_quarantined_tampering("symlink")

    def test_foreign_hardlink_quarantines_without_publication(self):
        self.assert_quarantined_tampering("hardlink")

    def test_same_inode_journal_tampering_quarantines_without_publication(self):
        self.assert_quarantined_tampering("journal")

    def test_same_inode_staging_tampering_quarantines_without_publication(self):
        self.assert_quarantined_tampering("staging")

    def assert_quarantined_tampering(self, attack):
        original = outputs.OutputBroker.accept
        injected = []

        def tamper(broker, payload):
            target = payload["operation"] == ("commit" if attack == "staging" else "begin")
            if target and not injected:
                if attack == "symlink":
                    os.symlink(self.sentinel, broker.artifacts.path / "foreign")
                elif attack == "hardlink":
                    os.link(self.sentinel, broker.artifacts.path / "foreign")
                else:
                    path = (broker.config.path / outputs.JOURNAL if attack == "journal"
                            else broker.artifacts.path / broker.pending["stage"])
                    with path.open("r+b") as stream:
                        stream.write(b"!")
                        stream.flush()
                        os.fsync(stream.fileno())
                injected.append(True)
            return original(broker, payload)

        with patch.object(executor, "_command_for_runtime", return_value=self.command("normal")), \
                patch.object(outputs.OutputBroker, "accept", tamper):
            if attack in ("symlink", "hardlink"):
                with self.assertRaises(domain.TrainingRunError) as error:
                    self.start()
                self.assertEqual(error.exception.code, "cancellation_requires_intervention")
                run = self.store.get(self.run.run_id)
            else:
                run = self.start()
        self.assertEqual(injected, [True])
        self.assertNotEqual(run.state, "SUCCEEDED")
        self.assertFalse((self.workspace_path() / "artifacts" / "summary.json").exists())
        self.assertTrue(self.controller.reconcile(run.run_id,
            expected_revision=run.revision).requires_intervention)
        self.assertEqual(self.sentinel.read_bytes(), b"preserve")

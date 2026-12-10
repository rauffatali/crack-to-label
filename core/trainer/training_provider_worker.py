"""Isolated version-two transport; provider imports require authenticated admission."""

import hashlib
import os
from pathlib import Path
import sys
import threading
import time


class _ProviderCancelled(Exception):
    pass


def _provider_failure(error, *, accelerated=False):
    from core.trainer import training_run as d
    if isinstance(error,d.TrainingRunError) and error.code in d.WORKER_PROVIDER_FAILURES:
        return error.code
    # Do not import a heavyweight framework on the failure path. Only a
    # typed CUDA OOM from the already-admitted runtime gets this code.
    if accelerated:
        torch=sys.modules.get("torch")
        oom=getattr(getattr(torch,"cuda",None),"OutOfMemoryError",None)
        cause=error
        seen=set()
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            if isinstance(oom,type) and isinstance(cause,oom):
                return "cuda_out_of_memory"
            cause=cause.__cause__ or cause.__context__
    return "provider_execution_failed"


def _framework_site():
    executable = Path(sys.executable)
    if not executable.is_absolute():
        return None
    environment = executable.parent.parent
    site = (environment / "Lib" / "site-packages" if sys.platform == "win32" else
            environment / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")
    if (not (environment / "pyvenv.cfg").is_file() or not (site / "ultralytics-8.4.2.dist-info").is_dir()
            or not (site / "torch-2.8.0+cu126.dist-info").is_dir()):
        return None
    return site.resolve(strict=True)


def _serve(channel, identity, execute, *, namespace_staging=False, trusted_local=False):
    from core.trainer import training_executor_protocol as p
    from core.trainer import training_run as d
    from core.trainer import training_workspace as workspace
    from core.trainer.training_linux_containment import enforce
    decoder, queue = p.FrameDecoder(provider=True, bootstrap=True), []

    def receive(deadline):
        while not queue:
            if time.monotonic() >= deadline:
                raise TimeoutError("provider deadline")
            chunk = channel.read(4096, deadline)
            if not chunk:
                decoder.eof()
                raise EOFError("provider EOF")
            queue.extend(decoder.feed(chunk))
        return queue.pop(0)

    bootstrap = p.ProviderBootstrap.decode(d._canonical(receive(time.monotonic() + 10)))
    protocol, request = p.ProviderProtocol(bootstrap), bootstrap.request()
    if hashlib.sha256(d._canonical(request["execution"])).hexdigest() != request["request_sha256"]:
        d._fail("provider_preflight_failed")
    from core.trainer.training_trusted_local import is_trusted_local, open_stage, validate_request
    if trusted_local != is_trusted_local(request["execution"]) or trusted_local and namespace_staging:
        d._fail("executor_unavailable")
    if trusted_local:
        plan = d._plan.training_plan_from_dict(request["execution"]["plan"])
        validate_request(request["execution"], plan)
        with open_stage(request["trusted_stage"]) as stage:
            if workspace._names(stage):
                d._fail("runtime_conflict")
    else:
        from core.trainer.training_producer_staging import receive as receive_staging
        receive_staging(request, namespace_staging=namespace_staging)
    retained = namespace_staging or trusted_local
    from core.trainer.training_capacity import local_research
    local=local_research(request["execution"])
    with workspace.open_admitted(request["workspace"], request["binding"], request["request_sha256"],local=local):
        pass
    root = Path(__file__).resolve(strict=True).parents[2]
    code = [root / "core" / "trainer", root / "core" / "storage", root / "models" / "ultralytics" / "train"]
    code += [root / "models" / "__init__.py",
             root / "models" / "ultralytics" / "__init__.py"]
    framework_site = _framework_site() if retained else None
    if trusted_local and framework_site is None:
        d._fail("provider_preflight_failed")
    accelerator = request["execution"].get("accelerator")
    if accelerator is not None:
        from core.trainer.training_gpu import PROFILE, TRUSTED_PROFILE
        if not retained or accelerator["profile"] != (TRUSTED_PROFILE if trusted_local else PROFILE):
            d._fail("executor_unavailable")
    keywords = {"staging": 5, "_namespace_staging": True, "_framework_site": framework_site} if namespace_staging else {}
    if namespace_staging:
        from core.trainer.training_capacity import production_envelope, production_timing
        timing = production_timing(request["execution"])
        envelope = production_envelope(request["execution"]["model"]["resource_name"])
        if request["duration_seconds"] != timing.training:
            d._fail("provider_preflight_failed")
        keywords.update(_cpu_seconds=timing.cpu, _staged_file_bytes=envelope.file,
                        _framework_memory=envelope.memory)
    if accelerator is not None:
        keywords["_gpu"] = True
    if policy := request["execution"].get("cpu_policy"):
        from core.trainer.training_cpu_policy import constrain

        if not namespace_staging or trusted_local or accelerator is not None:
            d._fail("provider_preflight_failed")
        affinity_count = constrain(policy)
        os.write(2, f"strict-cpu-affinity {affinity_count}\n".encode("ascii"))
    if trusted_local:
        from core.trainer.training_capacity import production_timing, production_envelope
        timing = production_timing(request["execution"])
        if request["duration_seconds"] != timing.training:
            d._fail("provider_preflight_failed")
        if sys.platform == "linux":
            import resource
            from core.trainer.training_gpu import scope_for, ADDRESS_SPACE, HOST_MEMORY, uses_local_cuda_policy
            scope_for("self", memory_limit=None if uses_local_cuda_policy(request["execution"]) else HOST_MEMORY)
            envelope = production_envelope(request["execution"]["model"]["resource_name"])
            for kind, bound in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, envelope.file),
                                (resource.RLIMIT_AS, ADDRESS_SPACE if accelerator else envelope.memory),
                                (resource.RLIMIT_CPU, timing.cpu)):
                resource.setrlimit(kind, (bound, bound))
    else:
        enforce(inputs=Path(request["workspace"]["path"]) / "inputs", code=code,
                seconds=request["duration_seconds"], **keywords)

    def send(kind, payload, deadline):
        channel.write(protocol.encode(p.WORKER, kind, payload), deadline)

    send("ready", {"worker_identity": identity}, time.monotonic() + 10)
    value = receive(time.monotonic() + 30)
    payload = protocol.accept(p.CONTROLLER, d._canonical(value))
    if queue:
        d._fail("worker_protocol_mismatch")
    if value["kind"] == "cancel":
        send("stopped", {}, time.monotonic() + 1)
        return
    send("admitted_ack", payload, time.monotonic() + 5)
    deadline = time.monotonic() + request["duration_seconds"]
    completed, transaction = 0, 0
    last_heartbeat = time.monotonic()
    live_started = last_heartbeat
    live_enabled = retained and local and "evaluation" not in request["execution"]
    live_sample = None
    live_forced = False
    forced_count = 0

    def control(value):
        protocol.accept(p.CONTROLLER, d._canonical(value))
        if value["kind"] == "cancel":
            send("stopped", {}, min(deadline, time.monotonic() + 1))
            raise _ProviderCancelled()
        return value["payload"]

    def cancelled():
        nonlocal last_heartbeat, live_sample, live_forced, forced_count
        if time.monotonic() >= deadline:
            raise TimeoutError("provider deadline")
        try:
            control(receive(min(deadline, time.monotonic() + .001)))
            d._fail("worker_protocol_mismatch")
        except TimeoutError:
            pass
        # Local training keeps its existing five-second heartbeat cadence. At
        # most four phase reports per epoch plus initialization/finalization
        # can be immediate: 24h/5s + 4*500 + 500 progress + handshake < 20k frames.
        # The negotiated recovery extension reserves up to 499 additional saves.
        forced = live_forced and forced_count < 4 * request["epochs"] + 2
        if forced or time.monotonic() - last_heartbeat >= (5 if local else .5):
            payload = {"completed": completed}
            if live_sample is not None:
                payload["live"] = {**live_sample, "elapsed_ms": min(request["duration_seconds"] * 1000,
                    max(live_sample["elapsed_ms"], int((time.monotonic() - live_started) * 1000)))}
            send("heartbeat", payload, deadline)
            last_heartbeat = time.monotonic()
            if forced:
                forced_count += 1
            live_forced = False
            if live_sample is not None and live_sample["phase"] == "epoch_complete":
                live_sample = None
        return False

    def update_live(value, *, force=False):
        nonlocal live_sample, live_forced
        live_sample, live_forced = value, force

    def progress(number):
        nonlocal completed, live_sample, live_forced
        cancelled()
        send("progress", {"completed": number, "total": request["epochs"]}, deadline)
        completed = number
        live_sample = None
        live_forced = False

    def publish_recovery(fact):
        nonlocal last_heartbeat
        if not protocol.recovery_enabled:
            d._fail("worker_protocol_mismatch")
        cancelled()
        send("recovery_checkpoint", fact, deadline)
        message = receive(deadline)
        response = control(message)
        if message["kind"] != "recovery_ack" or response != fact:
            d._fail("worker_protocol_mismatch")
        last_heartbeat = time.monotonic()

    def output(operation, value):
        nonlocal transaction
        if retained:
            d._fail("worker_protocol_mismatch")
        cancelled()
        transaction += 1
        send("output", {"transaction": transaction, "operation": operation, "value": value}, deadline)
        message = receive(deadline)
        response = control(message)
        if message["kind"] != "output_ack" or response["transaction"] != transaction:
            d._fail("worker_protocol_mismatch")
        return response

    try:
        if retained:
            from models.ultralytics.train.worker import _AdmittedFramework
            context = _AdmittedFramework(request, framework_site, accelerator=accelerator,
                stage=Path(request["trusted_stage"]["path"]) if trusted_local else None)
            if live_enabled:
                context.live = update_live
            if protocol.recovery_enabled:
                context.recovery = publish_recovery
            result = execute(request, progress, cancelled, output, framework=context)
        else:
            result = execute(request, progress, cancelled, output)
        cancelled()
        if trusted_local:
            with workspace.open_admitted(request["workspace"], request["binding"], request["request_sha256"],local=local):
                pass
        send("staged_result" if retained else "result", result, deadline)
    except _ProviderCancelled:
        pass
    except BaseException as error:
        try:
            cause = error
            for _ in range(3):
                frame = cause.__traceback__
                preceding = None
                while frame is not None and frame.tb_next is not None:
                    preceding = frame
                    frame = frame.tb_next
                if frame is None:
                    break
                if frame.tb_frame.f_code.co_name == "_fail" and preceding is not None:
                    frame = preceding
                code = frame.tb_frame.f_code
                diagnostic = (f"provider execution: {type(cause).__name__} "
                              f"{Path(code.co_filename).name}:{frame.tb_lineno} {code.co_name} "
                              f"errno={getattr(cause, 'errno', None)}\n")
                if isinstance(cause, MemoryError) and namespace_staging:
                    with open("/proc/self/status", "rb") as stream:
                        usage = [row for row in stream.read(65536).splitlines()
                                 if row.startswith((b"VmPeak:", b"VmSize:", b"VmHWM:"))]
                    os.write(2, b"\n".join(usage) + b"\n")
                os.write(2, diagnostic.encode("ascii", "replace")[:512])
                cause = cause.__cause__ or cause.__context__
                if cause is None:
                    break
        except OSError:
            pass
        from core.trainer.training_gpu import uses_local_cuda_policy
        failure = _provider_failure(error, accelerated=uses_local_cuda_policy(request["execution"]))
        send("failed", {"code": failure}, deadline)
    protocol.eof()


def _execute(request, progress, cancelled, output, *, framework=None):
    from models.ultralytics.train.worker import execute
    return execute(request, progress, cancelled, output, _framework=framework)


def _main():
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        return 2
    platform = sys.argv[1]
    root = str(Path(__file__).resolve(strict=True).parents[2])
    sys.path.insert(0, root)
    if platform in ("linux", "linux-staged", "linux-trusted") and sys.platform == "linux" and len(sys.argv) == 7:
        if sys.argv[2:4] != ["3", "4"]:
            return 2
        from core.trainer import training_process_linux as native
        if platform == "linux-staged":
            from core.trainer.training_namespace_owner import enter_provider
            identity = enter_provider({"platform": "linux", "pid": int(sys.argv[4]),
                                      "boot_id": sys.argv[5], "start_ticks": sys.argv[6]})
        else:
            from core.trainer.training_probe_worker import _linux_parent
            _linux_parent(int(sys.argv[4]), sys.argv[5], sys.argv[6])
            identity = native._identity(os.getpid())
        from core.trainer.training_launch_linux import _wait_fd
        import select
        incoming, outgoing = int(sys.argv[2]), int(sys.argv[3])

        class Channel:
            def read(self, size, deadline):
                while True:
                    try:
                        return os.read(incoming, size)
                    except BlockingIOError:
                        _wait_fd(incoming, select.POLLIN, deadline)

            def write(self, data, deadline):
                while data:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("provider deadline")
                    try:
                        count = os.write(outgoing, data)
                        if count <= 0:
                            raise BrokenPipeError("provider write")
                        data = data[count:]
                    except BlockingIOError:
                        _wait_fd(outgoing, select.POLLOUT, deadline)
        channel = Channel()
    elif platform in ("windows", "windows-trusted") and sys.platform == "win32" and len(sys.argv) == 3:
        import ctypes
        from core.trainer import training_launch_windows as native
        k = native._api()
        k.GetCurrentProcess.argtypes = []
        k.GetCurrentProcess.restype = ctypes.c_void_p
        channel, identity = native._Pipe(int(sys.argv[2])), native._identity(k.GetCurrentProcess())
    else:
        return 2
    _serve(channel, identity, _execute, namespace_staging=platform == "linux-staged",
           trusted_local=platform in ("linux-trusted", "windows-trusted"))
    return 0


if __name__ == "__main__":
    try:
        status = _main()
    except BaseException as error:
        import json
        try:
            os.write(2, json.dumps({"phase": "provider_bootstrap", "type": type(error).__name__,
                "code": getattr(error, "code", None), "errno": getattr(error, "errno", None),
                "reason": getattr(error, "reason", None)}).encode()[:1024])
        except OSError:
            pass
        status = 2
    sys.exit(status)

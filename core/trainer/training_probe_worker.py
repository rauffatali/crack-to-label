"""Fixed isolated contract probe. No project, dataset or training access."""

import os
from pathlib import Path
import sys
import time


def _linux_parent(pid, boot_id, ticks):
    """Install parent-death containment before any package import."""
    import ctypes
    import signal

    def matches():
        if os.getppid() != pid:
            return False
        with open("/proc/sys/kernel/random/boot_id", "rb") as stream:
            boot = stream.read(65).decode("ascii").strip()
        with open(f"/proc/{pid}/stat", "rb") as stream:
            stat = stream.read(8193)
        return boot == boot_id and len(stat) <= 8192 and stat.rsplit(b")", 1)[1].split()[19].decode("ascii") == ticks

    if not matches():
        raise RuntimeError("parent identity")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or not matches():
        raise RuntimeError("parent containment")


def _serve(channel, identity, *, clock=time.monotonic):
    from core.trainer import training_executor_protocol as p
    from core.trainer import training_run as d
    decoder = p.FrameDecoder()
    hard = clock() + 60
    queued = []

    def receive(deadline):
        while not queued:
            if clock() >= min(hard, deadline):
                raise TimeoutError("probe receive deadline")
            chunk = channel.read(4096, min(hard, deadline))
            if clock() >= min(hard, deadline):
                raise TimeoutError("probe receive deadline")
            if not chunk:
                decoder.eof()
                raise EOFError("probe EOF")
            queued.extend(decoder.feed(chunk))
        if clock() >= min(hard, deadline):
            raise TimeoutError("probe receive deadline")
        return queued.pop(0)

    bootstrap = p.Bootstrap.decode(d._canonical(receive(min(hard, clock() + 10))))
    protocol = p.Protocol(bootstrap)

    def send(kind, payload, deadline):
        channel.write(protocol.encode(p.WORKER, kind, payload), min(hard, deadline))

    send("ready", {"worker_identity": identity}, clock() + 10)
    admission_deadline = min(hard, clock() + 30)
    value = receive(admission_deadline)
    if clock() >= admission_deadline:
        raise TimeoutError("probe admission deadline")
    payload = protocol.accept(p.CONTROLLER, d._canonical(value))
    decoder.eof()
    if queued:
        d._fail("worker_protocol_mismatch")
    if value["kind"] == "cancel":
        send("stopped", {}, clock() + 1)
        protocol.eof()
        return
    # No operation can precede successful authentication and complete ack delivery.
    result_deadline = min(hard, clock() + 5)
    if clock() >= admission_deadline:
        raise TimeoutError("probe admission deadline")
    send("admitted_ack", payload, min(admission_deadline, result_deadline))
    if clock() >= min(admission_deadline, result_deadline):
        raise TimeoutError("probe result deadline")
    passed = _probe()
    send("progress", {"completed": 1}, result_deadline)
    send("result", {"passed": passed}, result_deadline)
    protocol.eof()


def _probe():
    return b"probe"[::-1] == b"eborp"


def _main():
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        return 2
    platform = sys.argv[1]
    if platform == "linux" and sys.platform == "linux" and len(sys.argv) == 7:
        _linux_parent(int(sys.argv[4]), sys.argv[5], sys.argv[6])
    elif not (platform == "windows" and sys.platform == "win32" and len(sys.argv) == 3):
        return 2
    # -I/-S exclude CWD, PYTHONPATH and site hooks. Only this code's root is added.
    root = str(Path(__file__).resolve(strict=True).parents[2])
    sys.path.insert(0, root)
    if platform == "windows":
        import ctypes
        from core.trainer import training_launch_windows as native
        k = native._api()
        k.GetCurrentProcess.argtypes = []; k.GetCurrentProcess.restype = ctypes.c_void_p
        identity = native._identity(k.GetCurrentProcess())
        channel = native._Pipe(int(sys.argv[2]))
    else:
        from core.trainer import training_process_linux as native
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
                        raise TimeoutError("probe I/O deadline")
                    try:
                        count = os.write(outgoing, data)
                        if count <= 0:
                            raise BrokenPipeError("probe write")
                        data = data[count:]
                    except BlockingIOError:
                        _wait_fd(outgoing, select.POLLOUT, deadline)
        identity = native._identity(os.getpid())
        channel = Channel()
    _serve(channel, identity)
    return 0


if __name__ == "__main__":
    try:
        status = _main()
    except BaseException:
        status = 2
    sys.exit(status)

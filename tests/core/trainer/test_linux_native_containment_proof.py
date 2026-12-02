"""Standalone hosted-runner qualification; imports no application or framework code."""

import ctypes as c
import errno
import hashlib
import hmac
import json
import os
from pathlib import Path
import platform
import selectors
import shutil
import signal
import stat
import struct
import sys
import tempfile
import time
import unittest

if sys.platform == "linux":
    import resource


MAX_FRAME = 32768
READ_EXECUTE = 1 | 4 | 8
SENTINEL = b"immutable-native-fixture"


class Ruleset(c.Structure):
    _fields_ = [("filesystem", c.c_uint64)]


class PathRule(c.Structure):
    _pack_ = 1
    _fields_ = [("access", c.c_uint64), ("fd", c.c_int32)]


class Filter(c.Structure):
    _fields_ = [("code", c.c_ushort), ("jt", c.c_ubyte),
               ("jf", c.c_ubyte), ("value", c.c_uint32)]


class Program(c.Structure):
    _fields_ = [("length", c.c_ushort), ("filters", c.POINTER(Filter))]


def native():
    api = c.CDLL(None, use_errno=True)
    api.syscall.restype = c.c_long
    api.prctl.restype = c.c_int
    api.open.argtypes, api.open.restype = [c.c_char_p, c.c_int, c.c_uint], c.c_int
    api.openat.argtypes, api.openat.restype = [c.c_int, c.c_char_p, c.c_int, c.c_uint], c.c_int
    api.write.argtypes, api.write.restype = [c.c_int, c.c_void_p, c.c_size_t], c.c_ssize_t
    api.ftruncate.argtypes, api.ftruncate.restype = [c.c_int, c.c_longlong], c.c_int
    for name, args in (("unlink", [c.c_char_p]), ("mkdir", [c.c_char_p, c.c_uint]),
                       ("rename", [c.c_char_p, c.c_char_p]), ("link", [c.c_char_p, c.c_char_p]),
                       ("socket", [c.c_int, c.c_int, c.c_int])):
        fn = getattr(api, name)
        fn.argtypes, fn.restype = args, c.c_int
    api.mmap.argtypes = [c.c_void_p, c.c_size_t, c.c_int, c.c_int, c.c_int, c.c_longlong]
    api.mmap.restype = c.c_void_p
    return api


def checked(value):
    if value < 0:
        raise OSError(c.get_errno(), "native qualification API failed")
    return value


def sandbox(api, root, output, abi, allow_exec):
    # Only the authenticated pipe survives; Landlock cannot revoke preopened files.
    ceiling = min(resource.getrlimit(resource.RLIMIT_NOFILE)[0], 1048576)
    os.closerange(0, output)
    os.closerange(output + 1, ceiling)
    assert stat.S_ISFIFO(os.fstat(output).st_mode)
    for kind, value in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 0),
                        (resource.RLIMIT_NOFILE, 64), (resource.RLIMIT_NPROC, 32),
                        (resource.RLIMIT_AS, 512 * 1024 * 1024)):
        resource.setrlimit(kind, (value, value))
    resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
    checked(api.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    handled = (1 << 15) - 1
    if abi >= 5:
        handled |= 1 << 15  # IOCTL_DEV
    rules = Ruleset(handled)
    fd = checked(api.syscall(444, c.byref(rules), c.sizeof(rules), 0))
    try:
        grants = [(root / "allowed", READ_EXECUTE)]
        if allow_exec:
            grants += [(Path(name), READ_EXECUTE) for name in ("/lib", "/lib64", "/usr/lib")
                       if Path(name).is_dir()]
            if Path("/etc/ld.so.cache").is_file():
                grants.append((Path("/etc/ld.so.cache"), 4))
        for path, access in grants:
            parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(access, parent)
                checked(api.syscall(445, fd, 1, c.byref(rule), 0))
            finally:
                os.close(parent)
        checked(api.syscall(446, fd, 0))
    finally:
        os.close(fd)
    # x86-64 only: deny alternate ABI, networking, descendants and namespace escapes.
    denied = {41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
              56, 57, 58, 62, 101, 155, 165, 166, 246, 272, 288, 299, 303, 304,
              307, 308, 310, 311, 313, 321, 323, 425, 426, 427, 435}
    if not allow_exec:
        denied |= {59, 322}
    instructions = [Filter(0x20, 0, 0, 4), Filter(0x15, 1, 0, 0xc000003e),
                    Filter(0x06, 0, 0, 0x80000000), Filter(0x20, 0, 0, 0),
                    Filter(0x45, 0, 1, 0x40000000), Filter(0x06, 0, 0, 0x80000000)]
    for number in sorted(denied):
        instructions += [Filter(0x15, 0, 1, number), Filter(0x06, 0, 0, 0x50000 | errno.EPERM)]
    instructions.append(Filter(0x06, 0, 0, 0x7fff0000))
    filters = (Filter * len(instructions))(*instructions)
    program = Program(len(filters), filters)
    checked(api.prctl(22, 2, c.byref(program), 0, 0))
    assert api.prctl(39, 0, 0, 0, 0) == 1
    assert api.prctl(21, 0, 0, 0, 0) == 2
    retained = []
    for number in range(64):
        try:
            retained.append((number, os.fstat(number).st_mode))
        except OSError as error:
            if error.errno != errno.EBADF:
                raise
    assert len(retained) == 1 and retained[0][0] == output and stat.S_ISFIFO(retained[0][1])
    return {"no_new_privs": 1, "seccomp": 2, "handled_fs": handled,
            "writable_regular_fds_inherited": 0, "retained_pipe_fds": 1}


def denied_call(results, label, call, allowed=(errno.EACCES, errno.EPERM, errno.EXDEV)):
    c.set_errno(0)
    value = call()
    code = c.get_errno()
    results[label] = {"return": value, "errno": code}
    if value != -1 or code not in allowed:
        raise AssertionError("native denial failed: " + label)


def matrix(api, root):
    results = {}
    allowed = root / "allowed"
    with (allowed / "input").open("rb") as stream:
        assert stream.read() == SENTINEL
    results["positive_read"] = True
    for name in ("allowed/input", "outside/sentinel", "cache/settings", "temp/sentinel", "shm/sentinel"):
        path = os.fsencode(root / name)
        denied_call(results, "write:" + name, lambda p=path: api.open(p, os.O_WRONLY, 0))
        denied_call(results, "append:" + name, lambda p=path: api.open(p, os.O_WRONLY | os.O_APPEND, 0))
        denied_call(results, "truncate:" + name, lambda p=path: api.open(p, os.O_WRONLY | os.O_TRUNC, 0))
    for name in ("allowed/new", "outside/new", "cache/new", "temp/new", "shm/new"):
        path = os.fsencode(root / name)
        denied_call(results, "create:" + name,
                    lambda p=path: api.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    source = os.fsencode(allowed / "input")
    denied_call(results, "unlink", lambda: api.unlink(source))
    denied_call(results, "rename", lambda: api.rename(source, os.fsencode(allowed / "renamed")))
    denied_call(results, "hardlink", lambda: api.link(source, os.fsencode(root / "outside" / "linked")))
    denied_call(results, "mkdir", lambda: api.mkdir(os.fsencode(allowed / "newdir"), 0o700))
    denied_call(results, "symlink_target", lambda: api.open(os.fsencode(allowed / "alias"), os.O_WRONLY, 0))
    denied_call(results, "dotdot", lambda: api.open(os.fsencode(allowed / ".." / "outside" / "sentinel"), os.O_WRONLY, 0))
    directory = os.open(allowed, os.O_RDONLY | os.O_DIRECTORY)
    readonly = os.open(allowed / "input", os.O_RDONLY)
    try:
        denied_call(results, "dirfd", lambda: api.openat(directory, b"../outside/sentinel", os.O_WRONLY, 0))
        denied_call(results, "proc_fd_alias", lambda: api.open(os.fsencode("/proc/self/fd/" + str(readonly)), os.O_WRONLY, 0))
        denied_call(results, "readonly_fd_write", lambda: api.write(readonly, b"X", 1), (errno.EBADF,))
        denied_call(results, "readonly_fd_truncate", lambda: api.ftruncate(readonly, 0), (errno.EBADF, errno.EINVAL))
        c.set_errno(0)
        mapping = api.mmap(None, 4096, 3, 1, readonly, 0)
        results["shared_writable_mapping"] = {"failed": mapping == c.c_void_p(-1).value, "errno": c.get_errno()}
        assert mapping == c.c_void_p(-1).value and c.get_errno() in (errno.EACCES, errno.EPERM)
    finally:
        os.close(readonly)
        os.close(directory)
    denied_call(results, "network_socket", lambda: api.socket(2, 1, 0), (errno.EPERM,))
    denied_call(results, "descendant_fork", lambda: api.syscall(57), (errno.EPERM,))
    denied_call(results, "descendant_clone3", lambda: api.syscall(435, None, 0), (errno.EPERM,))
    return results


def encode(key, binding, payload):
    body = json.dumps({"binding": binding, "payload": payload}, sort_keys=True, separators=(",", ":")).encode()
    frame = json.dumps({"body": body.decode(), "mac": hmac.new(key, body, hashlib.sha256).hexdigest()},
                       separators=(",", ":")).encode()
    if len(frame) > MAX_FRAME:
        raise AssertionError("status frame exceeded limit")
    return frame


def inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            result[name] = ["symlink", os.readlink(path)]
        elif path.is_file():
            result[name] = [path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest()]
        elif path.is_dir():
            result[name] = ["directory"]
        else:
            raise AssertionError("unexpected fixture type")
    return result


def children(root, abi, execute=False, producer=None):
    key = os.urandom(32)
    binding = {"run_id": os.urandom(16).hex(), "plan_sha256": hashlib.sha256(SENTINEL).hexdigest(),
               "publication_sha256": hashlib.sha256(b"disposable-publication").hexdigest()}
    active = {}
    selector = selectors.DefaultSelector()
    try:
        for _ in range(1 if execute else 2):
            incoming, outgoing = os.pipe2(os.O_CLOEXEC)
            pid = os.fork()
            if pid == 0:
                try:
                    os.setpgid(0, 0)
                    os.environ.clear()
                    api = native()
                    custody = sandbox(api, root, outgoing, abi, execute)
                    payload = {"custody": custody, "uid": os.getuid(), "kind": "execute" if execute else "matrix"}
                    if not execute:
                        payload["results"] = matrix(api, root)
                        if producer is not None:
                            payload["broker_packet"] = producer(_)
                    frame = encode(key, binding, payload)
                    assert os.write(outgoing, frame) == len(frame)
                    if execute:
                        os.execve(root / "allowed" / "native-true", ["native-true"], {})
                    os._exit(0)
                except BaseException as error:
                    try:
                        frame = encode(key, binding, {"error": type(error).__name__, "message": str(error)[:300]})
                        os.write(outgoing, frame)
                    finally:
                        os._exit(1)
            os.close(outgoing)
            os.setpgid(pid, pid)
            os.set_blocking(incoming, False)
            active[pid] = {"fd": incoming, "data": bytearray(), "status": None}
            selector.register(incoming, selectors.EVENT_READ, pid)
        deadline = time.monotonic() + 12
        while any(row["status"] is None for row in active.values()) or selector.get_map():
            if time.monotonic() >= deadline:
                raise TimeoutError("owned native proof children exceeded deadline")
            for event, _ in selector.select(.05):
                row = active[event.data]
                chunk = os.read(row["fd"], 4096)
                if chunk:
                    row["data"].extend(chunk)
                    if len(row["data"]) > MAX_FRAME:
                        raise AssertionError("unbounded status")
                else:
                    selector.unregister(row["fd"])
            for pid, row in active.items():
                if row["status"] is None:
                    done, status = os.waitpid(pid, os.WNOHANG)
                    if done:
                        row["status"] = os.waitstatus_to_exitcode(status)
        evidence = []
        for row in active.values():
            envelope = json.loads(row["data"])
            body = envelope["body"].encode()
            assert hmac.compare_digest(envelope["mac"], hmac.new(key, body, hashlib.sha256).hexdigest())
            message = json.loads(body)
            assert message["binding"] == binding
            evidence.append({"exit": row["status"], **message["payload"]})
        return evidence
    finally:
        selector.close()
        for pid, row in active.items():
            if row["status"] is None:
                os.killpg(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            os.close(row["fd"])


@unittest.skipUnless(sys.platform == "linux", "Linux native qualification NOT RUN on this platform")
class LinuxNativeContainmentProof(unittest.TestCase):
    def test_l0_l1_native_readonly_child(self):
        print("LINUX_NATIVE_HOST " + json.dumps({"kernel": platform.release(),
            "architecture": platform.machine(), "uid": os.getuid(), "platform": sys.platform}), flush=True)
        self.assertEqual(platform.machine(), "x86_64", "UNQUALIFIED syscall architecture")
        self.assertNotEqual(os.getuid(), 0, "UNQUALIFIED privileged runner")
        self.assertEqual(len(__import__("threading").enumerate()), 1)
        self.assertTrue(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode)
        self.assertFalse(any(name.split(".")[0] in {"core", "models", "gui", "tests", "torch", "ultralytics"}
                             for name in sys.modules))
        api = native()
        c.set_errno(0)
        abi = api.syscall(444, None, 0, 1)
        print("LINUX_NATIVE_ABI " + json.dumps({"abi": abi, "errno": c.get_errno()}), flush=True)
        self.assertGreaterEqual(abi, 3, "UNQUALIFIED: enabled Landlock with REFER and TRUNCATE required")
        evidence = {"kernel": platform.release(), "architecture": platform.machine(), "landlock_abi": abi,
                    "refer": True, "truncate": True, "production_training_qualified": False}
        root = Path(tempfile.mkdtemp(prefix="ctl-linux-native-proof-")).resolve()
        try:
            filesystem = c.create_string_buffer(256)
            api.statfs.argtypes, api.statfs.restype = [c.c_char_p, c.c_void_p], c.c_int
            checked(api.statfs(os.fsencode(root), filesystem))
            magic = struct.unpack_from("@l", filesystem)[0] & 0xffffffff
            self.assertNotIn(magic, (0x01021997, 0x65735546), "UNQUALIFIED non-native scratch filesystem")
            evidence["filesystem_magic"] = hex(magic)
            for name in ("allowed", "outside", "cache", "temp", "shm"):
                (root / name).mkdir()
                (root / name / ("input" if name == "allowed" else "settings" if name == "cache" else "sentinel")).write_bytes(SENTINEL)
            (root / "allowed" / "alias").symlink_to("../outside/sentinel")
            # Parent positive controls use the same scratch filesystem and ordinary UID.
            control = root / "outside" / "positive"
            control.write_bytes(b"abc")
            with control.open("ab") as stream: stream.write(b"d")
            with control.open("r+b") as stream: stream.truncate(2)
            moved = root / "outside" / "moved"
            control.rename(moved)
            os.link(moved, control)
            moved.unlink(); control.unlink()
            evidence["parent_write_truncate_rename_link_delete_control"] = "PASS"
            executable = shutil.which("true")
            self.assertIsNotNone(executable, "UNQUALIFIED native positive-control executable unavailable")
            shutil.copyfile(executable, root / "allowed" / "native-true")
            (root / "allowed" / "native-true").chmod(0o500)
            before = inventory(root)
            evidence["execute"] = children(root, abi, execute=True)
            evidence["concurrent_writers"] = children(root, abi)
            evidence["sentinels_and_inventory_unchanged"] = inventory(root) == before
            print("LINUX_NATIVE_L0_L1 " + json.dumps(evidence, sort_keys=True), flush=True)
            for child in evidence["execute"] + evidence["concurrent_writers"]:
                self.assertEqual(child["exit"], 0, child)
                self.assertNotIn("error", child)
            self.assertTrue(evidence["sentinels_and_inventory_unchanged"])
        finally:
            self.assertTrue(root.name.startswith("ctl-linux-native-proof-"))
            shutil.rmtree(root)
            print("LINUX_NATIVE_CLEANUP " + json.dumps({"scratch_removed": not root.exists()}), flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

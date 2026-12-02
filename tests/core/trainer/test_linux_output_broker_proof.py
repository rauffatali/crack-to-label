"""Test-only parent output broker; no framework adaptation or production authority."""

import ctypes as c
import hashlib
import hmac
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


class Refused(Exception):
    pass


class Broker:
    """One trusted writer reserves logical bytes and inodes before filesystem I/O."""

    def __init__(self, root, binding, key, quota=487, file_limit=2):
        root.mkdir()
        self.path = root / "artifacts"
        self.path.mkdir()
        self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        info = os.fstat(self.fd)
        self.identity = (info.st_dev, info.st_ino)
        self.binding, self.key = binding, key
        self.quota, self.file_limit = quota, file_limit
        self.used = self.reserved = self.pending = 0
        self.files, self.seen = {}, set()
        self.lock = threading.Lock()

    def close(self):
        os.close(self.fd)

    def packet(self, nonce, path, data, binding=None, **extra):
        body = canonical({"binding": self.binding if binding is None else binding,
            "nonce": nonce, "path": path, "data": data.hex(), **extra})
        return canonical({"body": body.decode(), "mac": hmac.new(self.key, body, hashlib.sha256).hexdigest()}).decode()

    def _check(self):
        info = os.stat(self.path, follow_symlinks=False)
        if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != self.identity:
            raise Refused("identity")
        if set(os.listdir(self.fd)) != set(self.files):
            raise Refused("unknown-output")
        for name, pinned in self.files.items():
            info = os.stat(name, dir_fd=self.fd, follow_symlinks=False)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or (info.st_dev, info.st_ino, info.st_size) != pinned):
                raise Refused("output-alias")

    def apply(self, packet, cancel=False, fail_before_publish=False, crash_before_publish=False):
        with self.lock:
            try:
                if type(packet) is not str or len(packet.encode()) > 8192:
                    raise Refused("frame")
                envelope = json.loads(packet)
                if set(envelope) != {"body", "mac"} or type(envelope["body"]) is not str:
                    raise Refused("frame")
                body = envelope["body"].encode()
                if not hmac.compare_digest(envelope["mac"], hmac.new(self.key, body, hashlib.sha256).hexdigest()):
                    raise Refused("authentication")
                value = json.loads(body)
                if canonical(value) != body or set(value) != {"binding", "nonce", "path", "data"}:
                    raise Refused("schema")
                if value["binding"] != self.binding:
                    raise Refused("binding")
                nonce, path, encoded = value["nonce"], value["path"], value["data"]
                if type(nonce) is not str or not re.fullmatch(r"[a-z0-9-]{1,40}", nonce):
                    raise Refused("nonce")
                if nonce in self.seen:
                    raise Refused("replay")
                if path not in {"artifacts/base.bin", "artifacts/a.bin", "artifacts/b.bin"}:
                    raise Refused("path")
                if type(encoded) is not str or len(encoded) > 2048 or not re.fullmatch(r"(?:[0-9a-f]{2})*", encoded):
                    raise Refused("content")
                data = bytes.fromhex(encoded)
                self._check()
                name = path.split("/")[1]
                if name in self.files:
                    raise Refused("exists")
                if self.used + self.reserved + len(data) > self.quota:
                    raise Refused("quota")
                if len(self.files) + self.pending + 1 > self.file_limit:
                    raise Refused("file-count")
                self.seen.add(nonce)
                self.reserved += len(data)
                self.pending += 1
                stage, descriptor, published = ".txn-" + nonce, None, False
                try:
                    if cancel:
                        raise Refused("cancelled")
                    descriptor = os.open(stage, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                         0o600, dir_fd=self.fd)
                    view = memoryview(data)
                    while view:
                        count = os.write(descriptor, view)
                        if count <= 0:
                            raise Refused("short-write")
                        view = view[count:]
                    os.fsync(descriptor)
                    if crash_before_publish:
                        os._exit(23)
                    if fail_before_publish:
                        raise Refused("prepublish-failure")
                    info = os.fstat(descriptor)
                    if info.st_nlink != 1 or info.st_size != len(data):
                        raise Refused("output-alias")
                    os.rename(stage, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
                    self.files[name] = (info.st_dev, info.st_ino, info.st_size)
                    self.used += len(data)
                    published = True
                    return "accepted"
                finally:
                    if descriptor is not None:
                        os.close(descriptor)
                    if not published:
                        try:
                            os.unlink(stage, dir_fd=self.fd)
                        except FileNotFoundError:
                            pass
                    self.reserved -= len(data)
                    self.pending -= 1
            except Refused as error:
                return str(error)


def helper():
    path = Path(__file__).resolve().with_name("test_linux_native_containment_proof.py")
    specification = importlib.util.spec_from_file_location("owned_linux_proof", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@unittest.skipUnless(sys.platform == "linux", "Linux broker proof NOT RUN on this platform")
class LinuxParentBrokerProof(unittest.TestCase):
    def test_l2_native_producers_and_prewrite_quota(self):
        self.assertTrue(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode)
        proof = helper()
        api = proof.native()
        abi = proof.checked(api.syscall(444, None, 0, 1))
        self.assertGreaterEqual(abi, 3)
        self.assertNotEqual(os.getuid(), 0)
        root = Path(tempfile.mkdtemp(prefix="ctl-linux-broker-proof-")).resolve()
        key = os.urandom(32)
        binding = {"run_id": os.urandom(16).hex(), "plan_sha256": hashlib.sha256(b"plan").hexdigest(),
                   "publication_sha256": hashlib.sha256(b"publication").hexdigest()}
        brokers, watch = [], None
        evidence = {"kernel": os.uname().release, "landlock_abi": abi, "production_framework_adapted": False}
        try:
            for name in ("allowed", "outside", "cache", "temp", "shm"):
                (root / name).mkdir()
                leaf = "input" if name == "allowed" else "settings" if name == "cache" else "sentinel"
                (root / name / leaf).write_bytes(proof.SENTINEL)
            (root / "allowed" / "alias").symlink_to("../outside/sentinel")
            broker = Broker(root / "output", binding, key)
            brokers.append(broker)
            seed = broker.packet("seed", "artifacts/base.bin", b"B" * 485)
            self.assertEqual(broker.apply(seed), "accepted")
            api.inotify_init1.argtypes, api.inotify_init1.restype = [c.c_int], c.c_int
            api.inotify_add_watch.argtypes, api.inotify_add_watch.restype = [c.c_int, c.c_char_p, c.c_uint32], c.c_int
            watch = proof.checked(api.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC))
            proof.checked(api.inotify_add_watch(watch, os.fsencode(broker.path), 0x00000fce))
            self.assertEqual(broker.apply(broker.packet("overflow", "artifacts/a.bin", b"1234")), "quota")
            with self.assertRaises(BlockingIOError):
                os.read(watch, 8192)
            self.assertEqual((broker.path / "base.bin").stat().st_size, 485)
            self.assertEqual(sorted(os.listdir(broker.fd)), ["base.bin"])
            evidence["487_485_plus4"] = {"before": 485, "after": broker.used,
                "rejection": "quota", "inotify_mutation_events": 0}
            before = proof.inventory(root)

            def producer(index):
                denied = {}
                proof.denied_call(denied, "direct_broker_output_write",
                    lambda: api.open(os.fsencode(broker.path / "base.bin"), os.O_WRONLY, 0))
                return {"denial": denied, "packet": broker.packet("producer-" + str(index),
                    "artifacts/" + ("a.bin" if index == 0 else "b.bin"), b"XY")}

            native_children = proof.children(root, abi, producer=producer)
            self.assertEqual(proof.inventory(root), before)
            for child in native_children:
                self.assertEqual(child["exit"], 0, child)
            packets = [row["broker_packet"]["packet"] for row in native_children]
            with ThreadPoolExecutor(max_workers=2) as pool:
                decisions = list(pool.map(broker.apply, packets))
            self.assertEqual(sorted(decisions), ["accepted", "quota"])
            self.assertEqual((broker.used, broker.reserved, broker.pending), (487, 0, 0))
            self.assertEqual(sum(p.stat().st_size for p in broker.path.iterdir()), 487)
            self.assertTrue(os.read(watch, 8192))  # Positive control for the same watcher.
            evidence["native_children"] = native_children
            evidence["concurrent_decisions"] = decisions
            evidence["concurrent_total_bytes"] = broker.used
            accepted = packets[decisions.index("accepted")]
            self.assertEqual(broker.apply(accepted), "replay")
            self.assertEqual(broker.apply(seed), "replay")

            other = Broker(root / "transactions", binding, key, quota=20, file_limit=1)
            brokers.append(other)
            request = other.packet("cancel", "artifacts/a.bin", b"123")
            self.assertEqual(other.apply(request, cancel=True), "cancelled")
            self.assertEqual((other.used, other.reserved, len(list(other.path.iterdir()))), (0, 0, 0))
            self.assertEqual(other.apply(other.packet("fault", "artifacts/a.bin", b"123"), fail_before_publish=True), "prepublish-failure")
            self.assertEqual((other.used, other.reserved, len(list(other.path.iterdir()))), (0, 0, 0))
            self.assertEqual(other.apply(other.packet("first", "artifacts/a.bin", b"1")), "accepted")
            self.assertEqual(other.apply(other.packet("second", "artifacts/b.bin", b"1")), "file-count")
            refusals = {}
            for label, packet, expected in (
                ("cross_run", other.packet("cross", "artifacts/b.bin", b"1", binding={**binding, "run_id": "different"}), "binding"),
                ("traversal", other.packet("traversal", "../outside/sentinel", b"1"), "path"),
                ("depth", other.packet("depth", "artifacts/deep/a.bin", b"1"), "path"),
                ("sparse", other.packet("sparse", "artifacts/b.bin", b"", size=999999), "schema"),
                ("oversize", other.packet("oversize", "artifacts/b.bin", b"X" * 1025), "content")):
                refusals[label] = other.apply(packet)
                self.assertEqual(refusals[label], expected)
            tampered = json.loads(other.packet("tampered", "artifacts/b.bin", b"1"))
            tampered["mac"] = "0" * 64
            self.assertEqual(other.apply(canonical(tampered).decode()), "authentication")
            sentinel = root / "outside" / "sentinel"
            for alias in ("symlink", "hardlink"):
                path = other.path / "foreign"
                if alias == "symlink": path.symlink_to(sentinel)
                else: os.link(sentinel, path)
                self.assertEqual(other.apply(other.packet(alias, "artifacts/b.bin", b"1")), "unknown-output")
                path.unlink()
                self.assertEqual(sentinel.read_bytes(), proof.SENTINEL)
            evidence["refusals"] = refusals
            evidence["replay_authentication_alias_cancel_prepublish_failure"] = "PASS"

            crashed = Broker(root / "crashed", binding, key, quota=20)
            brokers.append(crashed)
            pid = os.fork()
            if pid == 0:
                crashed.apply(crashed.packet("crash", "artifacts/a.bin", b"123"), crash_before_publish=True)
                os._exit(99)
            deadline = time.monotonic() + 5
            while True:
                done, status = os.waitpid(pid, os.WNOHANG)
                if done:
                    break
                if time.monotonic() >= deadline:
                    os.kill(pid, 9)
                    os.waitpid(pid, 0)
                    self.fail("owned broker crash fixture exceeded deadline")
                time.sleep(.01)
            self.assertEqual((done, os.waitstatus_to_exitcode(status)), (pid, 23))
            self.assertFalse((crashed.path / "a.bin").exists())
            self.assertEqual(crashed.apply(crashed.packet("after-crash", "artifacts/b.bin", b"1")), "unknown-output")
            self.assertEqual(sum(p.stat().st_size for p in crashed.path.iterdir()), 3)
            evidence["broker_crash"] = {"exit": 23, "published": False, "orphan_bytes": 3,
                "next_admission": "unknown-output", "automatic_recovery": False}
            self.assertFalse(any(name.split(".")[0] in {"core", "models", "gui", "tests", "torch", "ultralytics"} for name in sys.modules))
            print("LINUX_NATIVE_L2 " + json.dumps(evidence, sort_keys=True), flush=True)
        finally:
            if watch is not None: os.close(watch)
            for broker in brokers: broker.close()
            self.assertTrue(root.name.startswith("ctl-linux-broker-proof-"))
            shutil.rmtree(root)
            print("LINUX_BROKER_CLEANUP " + json.dumps({"scratch_removed": not root.exists()}), flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

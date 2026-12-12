"""Per-version OS locks survive process overlap and release on process exit."""

from contextlib import contextmanager
import os

from core.storage import paths
from . import training_runtime as native
from .model_lake import ModelLakeError

_NAMESPACE = "annotation-use-v1"


def _lock(fd, exclusive):
    if os.name == "nt":
        import msvcrt

        # Readers reserve one byte beyond EOF. A writer must own every slot.
        for offset in range(1 if exclusive else 256):
            os.lseek(fd, offset, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 256 if exclusive else 1)
                return
            except OSError:
                if exclusive or offset == 255:
                    raise
    else:
        import fcntl

        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(fd, mode | fcntl.LOCK_NB)


@contextmanager
def hold(project, version_id, *, exclusive=False):
    """Acquire under the lake lock so retirement cannot race admission."""
    paths.validate_scope_id(version_id)
    name = version_id + ".lock"
    with native._pin(project.root) as root:
        if exclusive and paths.inspect_path(project.root / _NAMESPACE / name) is None:
            yield
            return
        with root.child(_NAMESPACE, create=not exclusive, existing=True) as locks:
            flags = os.O_RDWR
            if not exclusive and paths.inspect_path(locks.path / name) is None:
                flags |= os.O_CREAT | os.O_EXCL
            with locks.file(name, flags) as fd:
                if os.fstat(fd).st_size:
                    raise ModelLakeError("unsafe_path")
                try:
                    _lock(fd, exclusive)
                except OSError as error:
                    raise ModelLakeError("unregister_loaded" if exclusive else "annotation_load_busy") from error
                yield

"""Small, image-only previews, isolated from the annotation/mask payload loader."""
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
import stat
import threading

from PIL import Image, ImageOps

from core.trainer.output_identity import _assert_safe_path, RawOutputValidationError

_MAX_ENTRIES = 512
_MAX_BYTES = 16 * 1024 * 1024
_lock = threading.RLock()
_decode_slots = threading.BoundedSemaphore(3)
_cache = OrderedDict()
_cache_bytes = 0


def _signature(root, path):
    info = _assert_safe_path(root, path)
    if info is None or not stat.S_ISREG(info.st_mode):
        raise FileNotFoundError("Image unavailable")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _encode_thumbnail(path, size):
    with Image.open(path) as source:
        # JPEG draft can reduce decoded pixels before resampling; EXIF orientation
        # is still respected, including rotations that exchange width and height.
        source.draft("RGB", (size, size))
        image = ImageOps.exif_transpose(source)
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=82)
        return buffer.getvalue()


def _get(key):
    with _lock:
        value = _cache.get(key)
        if value is not None:
            _cache.move_to_end(key)
        return value


def thumbnail(root, rel_path, size):
    global _cache_bytes
    root = Path(root)
    path = root / rel_path
    before = _signature(root, path)
    key = (str(path), before, size)
    value = _get(key)
    if value is not None:
        return value
    with _decode_slots:
        value = _get(key)
        if value is not None:
            return value
        value = _encode_thumbnail(path, size)
        if _signature(root, path) != before:
            raise RawOutputValidationError("input_changed", "Image changed while rendering preview.")
        if len(value) <= _MAX_BYTES:
            with _lock:
                previous = _cache.pop(key, None)
                if previous is not None:
                    _cache_bytes -= len(previous)
                _cache[key] = value
                _cache_bytes += len(value)
                while len(_cache) > _MAX_ENTRIES or _cache_bytes > _MAX_BYTES:
                    _, evicted = _cache.popitem(last=False)
                    _cache_bytes -= len(evicted)
        return value

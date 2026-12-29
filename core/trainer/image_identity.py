"""Verify encoded, decoded and likely recoded identities for sealed JPEG and PNG inputs."""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

from core.io.image import apply_exif_orientation
from . import materialized_snapshot as sealed
from .dataset_composition import CompositionError

MAX_PIXELS = 32 << 20
MAX_PAIR_PIXELS = 256 << 20
_CACHE_LIMIT = 24_000
_INDEX = OrderedDict()
_PAIR_RESULTS = OrderedDict()
_INDEX_LOCK = Lock()


class IndependenceUnverified(CompositionError):
    """An image or its lineage could not be verified safely."""


class TestOverlap(CompositionError):
    """Confirmed equivalent content or acquisition membership."""


class SuspectedCopy(IndependenceUnverified):
    """Full-resolution comparison indicates a possible recoding."""


@dataclass(frozen=True)
class ImageReference:
    snapshot: sealed.MaterializedSnapshot
    descriptor: sealed.MaterializedFileDescriptor
    name: str


@dataclass(frozen=True)
class Identity:
    digest: str
    size: tuple[int, int]
    color_screen: bytes | None
    texture_screen: bytes | None


def _native_png16(raw, orientation):
    import cv2

    try:
        decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError("Original 16-bit samples could not be decoded.") from exc
    if decoded is None or decoded.dtype != np.uint16:
        raise ValueError("Original 16-bit samples could not be decoded.")
    if decoded.ndim == 3:
        order = (2, 1, 0, 3) if decoded.shape[2] == 4 else (2, 1, 0)
        decoded = decoded[:, :, order]
        if decoded.shape[2] == 4 and np.all(decoded[:, :, 3] == 65535):
            decoded = decoded[:, :, :3]
    if orientation != 1:
        def upright(channel):
            return np.asarray(apply_exif_orientation(Image.fromarray(channel), orientation))
        decoded = upright(decoded) if decoded.ndim == 2 else np.stack(
            [upright(decoded[:, :, i]) for i in range(decoded.shape[2])], axis=2)
    return decoded


def _decode(reference):
    try:
        descriptor = reference.descriptor
        raw = sealed._read_file(reference.snapshot.path / descriptor.relative_path)
        sealed._verify_file_bytes(raw, descriptor)
        with Image.open(BytesIO(raw)) as image:
            if (image.format not in {"JPEG", "PNG"} or image.width * image.height > MAX_PIXELS
                    or getattr(image, "n_frames", 1) != 1):
                raise ValueError("Expected a single JPEG or PNG up to 32 Mi-pixels.")
            orientation = image.getexif().get(274, 1)
            if type(orientation) is not int or not 1 <= orientation <= 8:
                raise ValueError("Unsupported EXIF orientation.")
            if image.format == "PNG" and raw[24] == 16:
                return _native_png16(raw, orientation), image.format
            upright = ImageOps.exif_transpose(image)
            if "A" in upright.getbands() or "transparency" in upright.info:
                rgba = upright.convert("RGBA")
                if rgba.getchannel("A").getextrema() != (255, 255):
                    return np.asarray(rgba), image.format
            return np.asarray(upright.convert("RGB")), image.format
    except (OSError, ValueError, Image.DecompressionBombError, IndexError) as exc:
        raise IndependenceUnverified(f"Cannot verify image samples for {reference.name}.") from exc


def _measure(reference):
    native, _ = _decode(reference)
    height, width = native.shape[:2]
    word = "<u2" if native.dtype.itemsize == 2 else "u1"
    grayscale = native.ndim == 2
    shape = (height, width, 3) if grayscale else native.shape
    digest = sha256(sealed.canonical_json([shape, word]))
    for top in range(0, height, 128):
        strip = native[top:top + 128]
        if grayscale:
            strip = np.repeat(strip[:, :, None], 3, axis=2)
        digest.update(strip.astype(word, copy=False).tobytes())
    if native.dtype.itemsize == 2:
        return Identity(digest.hexdigest(), (width, height), None, None)
    rgb = Image.fromarray(native[:, :, :3])
    color = rgb.resize((16, 16), Image.Resampling.BOX).tobytes()
    texture = None
    if min(width, height) >= 16:
        x = np.linspace(0, width - 3, 24, dtype=int)[None, :]
        y = np.linspace(0, height - 1, 24, dtype=int)[:, None]
        plane = native[:, :, :3]
        weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        differences = (plane[y, x + 2].astype(np.float32) - plane[y, x]) @ weights
        texture = differences.astype("<f4", copy=False).tobytes()
    return Identity(digest.hexdigest(), (width, height), color, texture)


def identity(reference):
    # Callers load and hash-check the authoritative seals on every admission.
    # Cache derived evidence only, keyed by the verified encoded digest.
    key = reference.descriptor.sha256
    with _INDEX_LOCK:
        result = _INDEX.get(key)
        if result is not None:
            _INDEX.move_to_end(key)
            return result
    result = _measure(reference)
    with _INDEX_LOCK:
        _INDEX[key] = result
        if len(_INDEX) > _CACHE_LIMIT:
            _INDEX.popitem(last=False)
    return result


def _correlation(left, right):
    left = left - left.mean()
    right = right - right.mean()
    variance = float(np.sqrt(np.sum(left * left, dtype=np.float64) * np.sum(right * right, dtype=np.float64)))
    if variance == 0:
        return 0.0
    return float(np.sum(left * right, dtype=np.float64) / variance)


def _aligned_tiles(size, divisions=4):
    width, height = size
    for row in range(divisions):
        for col in range(divisions):
            yield (slice(row * height // divisions, (row + 1) * height // divisions),
                   slice(col * width // divisions, (col + 1) * width // divisions))


def _full_resolution_copy(left, right, size):
    # Each tile contributes equally to the texture score. A single shared
    # edge or crack must not dominate the evidence from the rest of the image.
    a, left_format = _decode(left)
    b, right_format = _decode(right)
    errors, color_errors, gradients, covariances = [], [], [], []
    for tile in _aligned_tiles(size, divisions=4 if min(size) >= 16 else 1):
        left_tile, right_tile = (data[tile][:, :, :3] for data in (a, b))
        p, q = (np.asarray(Image.fromarray(data).convert("L"), dtype=np.float32)
                for data in (left_tile, right_tile))
        errors.append(float(np.abs(p - q).mean()))
        color_errors.append(float(np.abs(left_tile.astype(np.int16) - right_tile).mean()))
        if min(p.std(), q.std()) > 1:
            covariances.append(_correlation(p, q))
        if p.shape[1] > 1:
            gx, gy = np.diff(p, axis=1), np.diff(q, axis=1)
            if min(gx.std(), gy.std()) > 1:
                gradients.append(_correlation(gx, gy))
    if "JPEG" in (left_format, right_format) and max(errors) <= 1.0 and max(color_errors) <= 2.0:
        # Very low error can also occur for distinct untextured scenes.
        # It is only evidence of a suspected match.
        return True
    return (len(gradients) >= min(8, len(errors)) and bool(covariances)
            and np.median(covariances) >= 0.72 and np.median(gradients) >= 0.32
            and np.mean(color_errors) <= 8)


def _screen(test, candidate):
    if test.color_screen is None or candidate.color_screen is None:
        return False
    left = np.frombuffer(test.color_screen, dtype=np.uint8).astype(np.int16)
    right = np.frombuffer(candidate.color_screen, dtype=np.uint8)
    if float(np.abs(left - right).mean()) > 8:
        return False
    if test.texture_screen is not None and candidate.texture_screen is not None:
        a, b = (np.frombuffer(item.texture_screen, dtype="<f4") for item in (test, candidate))
        if min(a.std(), b.std()) > 1 and _correlation(a, b) < 0.15:
            return False
    return True


class ImageIndex:
    """Index exact identities and bucket recoding candidates by upright dimensions."""

    def __init__(self, references):
        self.encoded = {}
        self.decoded = {}
        self.by_size = {}
        self.remaining_pixels = MAX_PAIR_PIXELS
        for ref in references:
            key = ref.descriptor.sha256
            if key in self.encoded:
                continue
            self.encoded[key] = ref
            measured = identity(ref)
            self.decoded.setdefault(measured.digest, ref)
            self.by_size.setdefault(measured.size, []).append((measured, ref))

    def check(self, reference):
        if other := self.encoded.get(reference.descriptor.sha256):
            raise TestOverlap(f"Identical encoded images: {reference.name} and {other.name}.")
        measured = identity(reference)
        if other := self.decoded.get(measured.digest):
            raise TestOverlap(f"Identical decoded images: {reference.name} and {other.name}.")
        for candidate, other in self.by_size.get(measured.size, ()):
            if _screen(measured, candidate) and self._check_pair(reference, other, measured.size):
                raise SuspectedCopy(f"Possible re-encoding: {reference.name} and {other.name}. "
                                    "Verify their origin and select an independently sourced snapshot.")

    def _check_pair(self, reference, other, size):
        key = tuple(sorted((reference.descriptor.sha256, other.descriptor.sha256)))
        with _INDEX_LOCK:
            if key in _PAIR_RESULTS:
                _PAIR_RESULTS.move_to_end(key)
                return _PAIR_RESULTS[key]
        width, height = size
        self.remaining_pixels -= width * height
        if self.remaining_pixels < 0:
            raise IndependenceUnverified(
                f"Comparison budget exceeded while checking {reference.name} and {other.name}. "
                "Use a smaller independently sourced selection."
            )
        matched = _full_resolution_copy(reference, other, size)
        with _INDEX_LOCK:
            _PAIR_RESULTS[key] = matched
            if len(_PAIR_RESULTS) > _CACHE_LIMIT:
                _PAIR_RESULTS.popitem(last=False)
        return matched

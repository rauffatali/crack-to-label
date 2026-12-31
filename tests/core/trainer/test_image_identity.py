from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from core.trainer import image_identity
from core.trainer.image_identity import ImageIndex, ImageReference, SuspectedCopy, TestOverlap, identity


class ImageIdentityTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def reference(self, name, raw):
        (self.root / name).write_bytes(raw)
        descriptor = SimpleNamespace(relative_path=name, sha256=sha256(raw).hexdigest(), byte_size=len(raw))
        return ImageReference(SimpleNamespace(path=self.root), descriptor, name)

    def png(self, name, image, **options):
        out = BytesIO()
        image.save(out, format="PNG", **options)
        return self.reference(name, out.getvalue())

    def test_cold_index_overlaps_decodes_and_warm_index_reuses_measurements(self):
        references = [
            self.png(f"parallel-{i}.png", Image.new("RGB", (32, 33), (i, 149, 221)))
            for i in range(12)
        ]
        second_active = Event()
        lock = Lock()
        active = peak = calls = 0
        measure = image_identity._measure

        def tracked(reference):
            nonlocal active, peak, calls
            with lock:
                active += 1
                calls += 1
                peak = max(peak, active)
                if active > 1:
                    second_active.set()
            try:
                second_active.wait(timeout=0.5)
                return measure(reference)
            finally:
                with lock:
                    active -= 1

        with patch.object(image_identity, "_measure", side_effect=tracked):
            cold = ImageIndex(references)
            warm = ImageIndex(references)
            with self.assertRaises(TestOverlap):
                warm.check(references[0])
        self.assertEqual(len(cold.decoded), 12)
        self.assertEqual(cold.decoded, warm.decoded)
        self.assertEqual(calls, 12)
        self.assertGreaterEqual(peak, 2)
        self.assertLessEqual(peak, 4)

    def test_invalid_payload_cannot_be_indexed_after_a_warm_scan(self):
        original = self.png("edited.png", Image.new("RGB", (37, 39), (41, 83, 123)))
        warm = ImageIndex([original])
        edited = self.png("edited.png", Image.new("RGB", (37, 39), (94, 135, 186)))
        warm.check(edited)
        invalid = self.reference("edited.png", b"invalid replacement image content")
        with self.assertRaises(image_identity.IndependenceUnverified):
            ImageIndex([invalid])

    def test_sixteen_bit_color_precision_survives_native_decode(self):
        data = np.zeros((12, 16, 3), dtype=np.uint16)
        data[2:10, 3:7] = 41601

        def rgb16(name, samples, compression):
            success, encoded = cv2.imencode(".png", samples, [cv2.IMWRITE_PNG_COMPRESSION, compression])
            self.assertTrue(success)
            return self.reference(name, encoded.tobytes())

        reference = rgb16("original.png", data, 6)
        distinct = rgb16("distinct.png", data + 1, 6)
        reencoded = rgb16("duplicate.png", data, 0)
        index = ImageIndex([reference])
        index.check(distinct)
        with self.assertRaises(TestOverlap):
            index.check(reencoded)
        gray = rgb16("equivalent-grayscale.png", data[:, :, 0], 6)
        with self.assertRaises(TestOverlap):
            index.check(gray)

    def test_sixteen_bit_grayscale_transparency_key_is_preserved(self):
        pixels = np.full((32, 40), 41601, dtype=np.uint16)
        pixels[0, 0] = 41602
        native = Image.fromarray(pixels)
        opaque = self.png("opaque16.png", native)
        keyed = self.png("transparent16.png", native, transparency=41601)
        self.assertNotEqual(identity(opaque).digest, identity(keyed).digest)


    def test_nonopaque_alpha_retains_its_native_channel(self):
        original = Image.new("RGBA", (32, 40), (100, 40, 80, 255))
        altered = original.copy()
        altered.putpixel((4, 6), (100, 40, 80, 50))
        first = self.png("opaque.png", original)
        second = self.png("alpha.png", altered)
        self.assertNotEqual(identity(first).digest, identity(second).digest)
        same = self.png("alpha-renamed.png", altered, compress_level=0)
        with self.assertRaises(TestOverlap):
            ImageIndex([second]).check(same)

    def test_lossy_copy_with_vertical_variation_only_is_suspected(self):
        rng = np.random.default_rng(12)
        rows = rng.integers(40, 210, (256, 1), dtype=np.uint8)
        source = Image.fromarray(np.repeat(rows, 256, axis=1))
        self.assert_roundtrip_suspected(source, 75)

    def test_heavily_compressed_concrete_crops_are_suspected(self):
        sample = Path(__file__).resolve().parents[3] / "assets/sample_dataset/images/1.jpg"
        with Image.open(sample) as image:
            upright = ImageOps.exif_transpose(image)
            for x, y in ((0, 1024), (512, 1536), (1024, 2048)):
                with self.subTest(x=x, y=y):
                    self.assert_roundtrip_suspected(upright.crop((x, y, x + 512, y + 512)), 30)

    def assert_roundtrip_suspected(self, source, quality):
        original = self.png("original.png", source)
        lossy = BytesIO()
        source.save(lossy, format="JPEG", quality=quality)
        with Image.open(lossy) as recoded:
            copy = self.png("recoded.png", recoded)
        with self.assertRaises(SuspectedCopy):
            ImageIndex([original]).check(copy)

    def test_shared_crack_geometry_does_not_establish_image_identity(self):
        def photograph(name, seed):
            rng = np.random.default_rng(seed)
            intensity = rng.normal(145, 16, (256, 256)).clip(0, 255).astype("uint8")
            image = Image.fromarray(intensity).filter(ImageFilter.GaussianBlur(1))
            ImageDraw.Draw(image).line([(124, 0), (120, 80), (138, 120), (128, 255)], fill=65, width=3)
            out = BytesIO()
            image.save(out, format="JPEG", quality=92)
            return self.reference(name, out.getvalue())

        first = photograph("acquisition-a.jpg", 18)
        second = photograph("acquisition-b.jpg", 51)
        ImageIndex([first]).check(second)

    def test_repository_concrete_photographs_with_matching_coarse_colors_are_distinct(self):
        sample = Path(__file__).resolve().parents[3] / "assets/sample_dataset/images"

        def crop(name, x, y):
            with Image.open(sample / name) as image:
                return ImageOps.exif_transpose(image).crop((x, y, x + 512, y + 512))

        a, b = crop("1.jpg", 2048, 512), crop("14.jpg", 1024, 0)
        reduced_a, reduced_b = (np.asarray(image.resize((16, 16), Image.Resampling.BOX), dtype=np.int16)
                                for image in (a, b))
        self.assertLess(float(np.abs(reduced_a - reduced_b).mean()), 8)
        index = ImageIndex([self.png("concrete-original.png", a)])
        distinct = BytesIO()
        b.save(distinct, format="JPEG", quality=92)
        index.check(self.reference("different-survey-photo.jpg", distinct.getvalue()))
        lossy = BytesIO()
        a.save(lossy, format="JPEG", quality=75)
        with Image.open(lossy) as recoded:
            copy = self.png("photo-after-jpeg-roundtrip.png", recoded)
        with self.assertRaises(SuspectedCopy):
            index.check(copy)

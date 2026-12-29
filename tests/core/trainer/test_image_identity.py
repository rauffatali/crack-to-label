from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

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

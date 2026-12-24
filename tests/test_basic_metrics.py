"""Run with PYTHONPATH=EWMBench python -m unittest discover -s tests."""

import math
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from basic_metrics import compute_basic_metrics


class TestBasicMetrics(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.gt = Path(root.name) / "gt"
        self.pred = Path(root.name) / "pred"
        self.reference = self.gt / "task" / "episode" / "video"
        self.output = self.pred / "task" / "episode" / "1" / "video"
        self.reference.mkdir(parents=True)
        self.output.mkdir(parents=True)

    def test_jpeg_reference_and_mixed_extensions(self):
        for name, value in [("frame_00000.jpg", 10), ("frame_00001.png", 20)]:
            Image.new("RGB", (8, 8), (0, 0, 0)).save(self.reference / name)
            target = (self.output / name).with_suffix(".jpeg")
            Image.new("RGB", (8, 8), (value,) * 3).save(target)

        scores = compute_basic_metrics(self.gt, self.pred)
        expected = sum(20 * math.log10(255 / value) for value in (10, 20)) / 2
        self.assertAlmostEqual(scores["psnr"]["task"]["episode"]["1"], expected)
        self.assertTrue(math.isfinite(scores["ssim"]["task"]["episode"]["1"]))

    def test_empty_or_duplicate_references_are_not_scored(self):
        with self.assertRaisesRegex(ValueError, "No frames"):
            compute_basic_metrics(self.gt, self.pred)
        img = Image.new("RGB", (8, 8))
        for suffix in (".png", ".jpg"):
            img.save(self.reference / ("frame_00000" + suffix))
        with self.assertRaisesRegex(ValueError, "Duplicate frame"):
            compute_basic_metrics(self.gt, self.pred)

    def test_misaligned_frames_are_not_scored(self):
        img = Image.new("RGB", (8, 8))
        img.save(self.reference / "frame_00000.png")
        img.save(self.output / "frame_00001.jpg")
        with self.assertRaisesRegex(ValueError, "frame_00000"):
            compute_basic_metrics(self.gt, self.pred)

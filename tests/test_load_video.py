import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

modules = ("trajectory_consistency", "scene_consistency", "diversity",
           "caption", "semantics", "basic_metrics")
with patch.dict(sys.modules, {"EWMBench." + name: Mock() for name in modules}):
    from EWMBench.utils import load_video


class LoadVideoTest(unittest.TestCase):
    def test_mixed_case_extensions_keep_frame_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, ext in enumerate(("JPG", "png", "JpEg")):
                Image.new("RGB", (4, 3), (i * 50,) * 3).save(Path(tmp) / f"{i}.{ext}")
            frames = load_video(tmp, return_tensor=False)
            self.assertEqual(frames.shape, (3, 3, 4, 3))
            np.testing.assert_array_equal(frames[:, 0, 0, 0], [0, 50, 100])

    def test_only_selected_frames_are_decoded(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(8):
                Image.new("RGB", (4, 3), (i,) * 3).save(Path(tmp) / f"{i}.png")
            with patch.object(Image, "open", wraps=Image.open) as opened:
                frames = load_video(tmp, num_frames=2, return_tensor=False)
            self.assertEqual(opened.call_count, 2)
            np.testing.assert_array_equal(frames[:, 0, 0, 0], [1, 5])
            first = transforms.ToTensor()(frames[0])
            actual = load_video(tmp, num_frames=2, data_transform=lambda images: transforms.ToTensor()(images[0]))
            torch.testing.assert_close(actual, first)

    def test_short_path_input_pads_without_reopening_the_last_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for i in range(2):
                Image.new("RGB", (4, 3), (i,) * 3).save(path / f"{i}.png")
            with patch.object(Image, "open", wraps=Image.open) as opened:
                frames = load_video(path, num_frames=4)
            self.assertEqual(opened.call_count, 2)
            self.assertEqual(tuple(frames.shape), (4, 3, 3, 4))
            self.assertEqual(frames[:, 0, 0, 0].tolist(), [0, 1, 1, 1])

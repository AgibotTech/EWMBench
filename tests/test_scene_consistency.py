import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import torch
from torchvision.utils import save_image


def load_scene_module():
    # Exercise the frame loader without importing the other benchmark models.
    package = ModuleType("EWMBench")
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "EWMBench")]
    modules = {name: Mock() for name in (
        "cv2", "decord", "omegaconf", "transformers", "dinov2.models",
    )}
    modules["EWMBench"] = package
    with patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path.copy()):
        import EWMBench.scene_consistency as scene
    return scene


class SceneConsistencyTest(unittest.TestCase):
    def test_single_frame_does_not_contribute_a_zero_score(self):
        scene = load_scene_module()
        model = Mock()
        model.forward_features.return_value = {"x_norm_patchtokens": torch.ones(1, 2, 3)}
        with tempfile.TemporaryDirectory() as directory:
            short, valid = Path(directory) / "short", Path(directory) / "valid"
            for folder, count in [(short, 1), (valid, 2)]:
                folder.mkdir()
                for i in range(count):
                    save_image(torch.zeros(3, 6, 8), folder / f"{i}.png")
            score, rows = scene.scene_consistency(model, [str(short), str(valid)], "cpu")

        self.assertAlmostEqual(score, 1.0, places=5)
        self.assertEqual([row["video_path"] for row in rows], [str(valid)])
        self.assertEqual(model.forward_features.call_count, 2)

    def test_empty_rank_can_participate_in_gather(self):
        scene = load_scene_module()
        self.assertEqual(scene.scene_consistency(None, [], "cpu"), (None, []))
        model = Mock()
        model.state_dict.return_value = {}
        scene.build_model_from_cfg.return_value = (model, None)
        scene.distribute_list_to_rank = Mock(return_value=[])
        scene.load_dimension_info = Mock(return_value=[])
        scene.get_world_size = Mock(return_value=2)
        for gathered, expected in [([], None), ([{"video_results": 0.75}], 0.75)]:
            with self.subTest(gathered=gathered), patch("torch.load", return_value={}):
                scene.gather_list_of_dict = Mock(return_value=gathered)
                result = scene.compute_scene_consistency("manifest", {"model": "weights"})
                scene.gather_list_of_dict.assert_called_once_with([])
                self.assertEqual(result, (expected, gathered))

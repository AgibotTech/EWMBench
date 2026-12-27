import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class VideoPathsTest(unittest.TestCase):
    def test_scene_scores_retain_their_trial_across_path_styles(self):
        modules = ("utils", "distributed", "trajectory_consistency", "scene_consistency",
                   "diversity", "caption", "semantics", "basic_metrics")
        with patch.dict(sys.modules, {"EWMBench." + name: Mock() for name in modules}):
            from EWMBench import EmbodiedWorldModelBenchmark

        scenes = [
            {"video_path": "dataset/1/pick/1/video", "video_results": 0.5},
            {"video_path": r"C:\dataset\1\pick\2\video", "video_results": 0.7},
            {"video_path": "dataset/1/pick/3/video/", "video_results": 0.9},
        ]
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "metrics.csv"
            benchmark = EmbodiedWorldModelBenchmark("cpu", directory)
            benchmark.merge_all_metrics_to_csv("demo", {"scene_consistency": [None, scenes]}, dest)
            with dest.open(newline="") as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual(
            [(r["trial_id"], r["scene_consistency"]) for r in rows if r["trial_id"]],
            [("1", "0.5"), ("2", "0.7"), ("3", "0.9")],
        )

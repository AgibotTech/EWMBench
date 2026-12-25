import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class LogicResultsTest(unittest.TestCase):
    def export(self, data):
        # The CSV merger only needs the existing metric results.
        modules = ("utils", "distributed", "trajectory_consistency", "scene_consistency",
                   "diversity", "caption", "semantics", "basic_metrics")
        with patch.dict(sys.modules, {"EWMBench." + name: Mock() for name in modules}):
            from EWMBench import EmbodiedWorldModelBenchmark

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scores.csv"
            benchmark = EmbodiedWorldModelBenchmark("cpu", directory)
            benchmark.merge_all_metrics_to_csv("sample", data, output)
            with output.open(newline="") as stream:
                return [row for row in csv.DictReader(stream) if row["task_id"] and not row["task_id"].startswith("#")]

    def test_logic_without_scene_results(self):
        rows = self.export({"logics": {"model_dataset_2_pick_cube_3": 1}})
        self.assertEqual(rows[0]["episode_id"], "pick_cube")
        self.assertEqual(rows[0]["trial_id"], "3")
        self.assertEqual(rows[0]["logic_constraints"], "1")

    def test_scene_trial_does_not_replace_logic_trials(self):
        rows = self.export({
            "scene_consistency": [0.8, [{"video_path": "root/2/pick_cube/1/video", "video_results": 0.8}]],
            "logics": {"model_dataset_2_pick_cube_1": 0, "model_dataset_2_pick_cube_2": 1},
        })
        self.assertEqual([(row["trial_id"], row["logic_constraints"]) for row in rows[:-1]],
                         [("1", "0"), ("2", "1")])
        self.assertEqual(rows[-1]["task_id"], "MEAN")
        self.assertEqual(float(rows[-1]["logic_constraints"]), 0.5)

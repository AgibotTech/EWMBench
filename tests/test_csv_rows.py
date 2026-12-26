import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class MetricRowsTest(unittest.TestCase):
    def export_rows(self, results):
        # Isolate CSV export from the optional model and video dependencies.
        modules = ("utils", "distributed", "trajectory_consistency", "scene_consistency",
                   "diversity", "caption", "semantics", "basic_metrics")
        with patch.dict(sys.modules, {"EWMBench." + name: Mock() for name in modules}):
            from EWMBench import EmbodiedWorldModelBenchmark

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.csv"
            benchmark = EmbodiedWorldModelBenchmark("cpu", directory)
            benchmark.merge_all_metrics_to_csv("sample", results, output)
            with output.open(newline="") as stream:
                rows = csv.DictReader(stream)
                return [r for r in rows if r["task_id"] and not r["task_id"].startswith("#")]

    def test_directory_names_are_preserved(self):
        rows = self.export_rows({
            "psnr": {"task_1": {"episode_1": {"01": 15, "1": 25}}},
        })
        self.assertEqual([(r["task_id"], r["trial_id"]) for r in rows[:-1]],
                         [("task_1", "01"), ("task_1", "1")])
        self.assertEqual(float(rows[-1]["psnr"]), 20)

    def test_missing_metrics_are_blank_and_zero_scores_count(self):
        first, second, third, mean = self.export_rows({
            "psnr": {"2": {"pick_cube": {"1": 0, "2": 30}}},
            "ssim": {"2": {"pick_cube": {"2": 0.5, "3": 1.0}}},
        })
        self.assertEqual((first["psnr"], first["ssim"]), ("0", ""))
        self.assertEqual((second["psnr"], second["ssim"]), ("30", "0.5"))
        self.assertEqual((third["psnr"], third["ssim"]), ("", "1.0"))
        self.assertEqual(mean["task_id"], "MEAN")
        self.assertEqual(float(mean["psnr"]), 15)
        self.assertEqual(float(mean["ssim"]), 0.75)

"""Exercise the CLI's result naming without starting a GPU job."""

import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


class ResultNamesTest(unittest.TestCase):
    def test_directory_spelling_does_not_change_result_name(self):
        benchmark = MagicMock()
        modules = {
            "torch": MagicMock(),
            "EWMBench": benchmark,
            "EWMBench.distributed": MagicMock(),
        }
        script = Path(__file__).resolve().parents[1] / "evaluate.py"
        with patch.dict(sys.modules, modules):
            main = runpy.run_path(str(script))["main"]
            for folder, expected in (
                ("runs/model_dataset", "model"),
                ("runs/model_dataset/", "model"),
                ("runs/model_dataset/.", "model"),
                ("runs/other_dataset/", "other"),
                ("runs/my_dataset_v2_dataset/", "my_dataset_v2"),
                ("runs/my_dataset_v2", "my_dataset_v2"),
            ):
                with self.subTest(folder=folder):
                    config = {
                        "save_path": "results",
                        "data": {"val_base": folder, "gt_path": "reference"},
                    }
                    with patch.dict(main.__globals__, load_config=lambda _: config), \
                            patch.object(sys, "argv", ["evaluate.py", "--dimension", "psnr"]):
                        main()
                    call = benchmark.EmbodiedWorldModelBenchmark.return_value.evaluate.call_args
                    self.assertEqual(call.kwargs["data_name"], expected)
                    self.assertEqual(call.kwargs["data_base"], folder)

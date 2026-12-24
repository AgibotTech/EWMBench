"""Run with PYTHONPATH=EWMBench python -m unittest discover -s tests."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import semantics


class SemanticResultsTest(unittest.TestCase):
    def run_trial(self, task, episode):
        with tempfile.TemporaryDirectory() as temp:
            generated = Path(temp) / 'model_dataset.json'
            reference = Path(temp) / 'gt_dataset.json'
            caption = {'General': 'move the blue cube'}
            generated.write_text(json.dumps({f'model_dataset_{task}_{episode}_1': caption}))
            reference.write_text(json.dumps({f'gt_dataset_{task}_{episode}': caption}))
            with patch.object(semantics, 'compute_metric_scores', return_value=[0.25]):
                return semantics.compute_semantics(str(generated), str(reference), None)

    def test_full_episode_id(self):
        scores = self.run_trial('7', 'pick_up_02')
        self.assertEqual(scores, {
            '7': {'pick_up_02': {'1': {'BLEUScore': 0.25, 'CLIPScore': 0.25}}}
        })

    def test_independent_evaluations(self):
        first = self.run_trial('1', 'a')
        second = self.run_trial('2', 'b')
        self.assertEqual(set(first), {'1'})
        self.assertEqual(set(second), {'2'})

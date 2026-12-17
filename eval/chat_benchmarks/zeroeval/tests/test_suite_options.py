import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from datasets import Dataset
from eval.chat_benchmarks.zeroeval.src.suite_options import select_dataset
from eval.chat_benchmarks.zeroeval.src.evaluation import zebra_grid_eval


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.data = Dataset.from_list([{"id": str(i)} for i in range(20)])

    def test_default_is_noop(self):
        self.assertIs(select_dataset(self.data, "id"), self.data)

    def test_subset_does_not_depend_on_source_order(self):
        forward = select_dataset(self.data, "id", limit=5, selection_seed=17)
        reverse = select_dataset(self.data.select(list(reversed(range(20)))), "id", limit=5, selection_seed=17)
        self.assertEqual(forward["id"], reverse["id"])
        self.assertNotEqual(forward["id"], select_dataset(self.data, "id", limit=5, selection_seed=18)["id"])

    def test_explicit_ids_and_invalid_selection(self):
        self.assertEqual(select_dataset(self.data, "id", sample_ids=["9", "2"])["id"], ["9", "2"])
        for kwargs in [{"sample_ids": ["missing"]}, {"sample_ids": ["1", "1"]}, {"limit": 0}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select_dataset(self.data, "id", **kwargs)


class ZebraScorerCompatibilityTests(unittest.TestCase):
    def _score(self, rows, **kwargs):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "outputs.json"
            path.write_text(json.dumps(rows))
            return zebra_grid_eval.eval_model("model%greedy", str(path), **kwargs)

    def setUp(self):
        self.solution = {"header": ["House", "Name"], "rows": [["1", "Alice"], ["2", "Bob"]]}
        self.correct = {"reasoning": "reason", "solution": {"House 1": {"Name": "Alice"}, "House 2": {"Name": "Bob"}}}

    def test_legacy_keys_and_scores_are_unchanged(self):
        rows = [{"id": "a", "size": "2*2", "output": [json.dumps(self.correct)]},
                {"id": "b", "size": "3*4", "output": ["invalid"]}]
        with patch.object(zebra_grid_eval, "private_solutions", {"a": self.solution, "b": self.solution}):
            result, parsed = self._score(rows)
        self.assertEqual(result, {
            "Model": "model", "Mode": "greedy", "Puzzle Acc": "50.00", "Cell Acc": "50.00",
            "No answer": "50.00", "Easy Puzzle Acc": "100.00", "Hard Puzzle Acc": "0.00",
            "Total Puzzles": 2, "Reason Lens": "6.00",
        })
        self.assertEqual(len(parsed), 1)

    def test_public_injection_does_not_use_private_solutions(self):
        rows = [{"id": "a", "size": "2*2", "output": [json.dumps(self.correct)]}]
        with patch.object(zebra_grid_eval, "private_solutions", {}):
            result, _ = self._score(rows, solutions={"a": self.solution}, allow_empty_groups=True, report_breakdown=True)
        self.assertEqual(result["Puzzle Acc"], "100.00")
        self.assertEqual(result["Breakdown"]["size_2x2"], {"accuracy": 100.0, "count": 1})
        self.assertEqual(result["Breakdown"]["hard"]["count"], 0)
        self.assertTrue(math.isnan(result["Breakdown"]["hard"]["accuracy"]))

    def test_all_invalid_public_subset_counts_as_incorrect(self):
        rows = [{"id": "a", "size": "2*2", "output": ["not JSON"]}]
        result, _ = self._score(rows, solutions={"a": self.solution}, allow_empty_groups=True)
        self.assertEqual(result["Puzzle Acc"], "0.00")
        self.assertEqual(result["No answer"], "100.00")


if __name__ == "__main__":
    unittest.main()

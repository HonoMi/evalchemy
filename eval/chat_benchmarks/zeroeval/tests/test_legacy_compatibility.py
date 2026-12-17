"""Compare opt-out behavior against the pre-extension repository snapshot."""

import ast
import json
import logging
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

from datasets import Dataset

_EVALCHEMY = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_EVALCHEMY))
sys.path.insert(0, str(_EVALCHEMY.parent / "lm-evaluation-harness"))

from eval.chat_benchmarks.zeroeval.src import task_configs


class LegacyCompatibilityTests(unittest.TestCase):
    def test_default_prompts_generation_artifacts_and_scores_match_snapshot(self):
        prefix = "eval/chat_benchmarks/zeroeval/"

        def legacy(path):
            try:
                return subprocess.check_output(
                    ["git", "show", f"11b256d:{prefix}{path}"], cwd=_EVALCHEMY,
                    stderr=subprocess.DEVNULL, text=True,
                )
            except subprocess.CalledProcessError:
                self.skipTest("Pre-extension snapshot 11b256d is unavailable")

        old_benchmark = legacy("eval_instruct.py")
        old_scorer = legacy("src/evaluation/zebra_grid_eval.py")
        source_dir = _EVALCHEMY / prefix

        # Keep the actual formatter functions while avoiding unused API clients
        # imported by unified_utils.py. No model or network access is required.
        formatter = types.ModuleType("eval.chat_benchmarks.zeroeval.src.unified_utils")
        tree = ast.parse((source_dir / "src/unified_utils.py").read_text())
        selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {"save_outputs", "clear_output"}]
        formatter.__dict__.update(json=json, result_format=task_configs.result_format,
                                  mapping_task_names=task_configs.mapping_task_names)
        exec(compile(ast.Module(body=selected, type_ignores=[]), "formatter", "exec"), formatter.__dict__)

        base = types.ModuleType("eval.task")

        class BaseBenchmark:
            def __init__(self, logger=None, system_instruction=None):
                self.logger = logger or logging.getLogger("ZeroEvalRegression")

        base.BaseBenchmark = BaseBenchmark

        def load(source, name, package):
            module = types.ModuleType(name)
            module.__package__ = package
            sys.modules[name] = module
            self.addCleanup(sys.modules.pop, name, None)
            exec(compile(source, name, "exec"), module.__dict__)
            return module

        package = "eval.chat_benchmarks.zeroeval"
        with patch.dict(sys.modules, {"eval.task": base, formatter.__name__: formatter}):
            old = load(old_benchmark, package + "._legacy_test", package)
            new = load((source_dir / "eval_instruct.py").read_text(), package + "._current_test", package)
        old_score = load(old_scorer, package + "._legacy_scorer_test", package + ".src.evaluation")
        new_score = load((source_dir / "src/evaluation/zebra_grid_eval.py").read_text(), package + "._current_scorer_test", package + ".src.evaluation")

        solution = {"header": ["House", "Name"], "rows": [["1", "Alice"], ["2", "Bob"]]}
        rows = [{"id": "a", "size": "2*2", "puzzle": "Alice lives on the left.", "solution": solution},
                {"id": "b", "size": "3*4", "puzzle": "Bob lives on the right.", "solution": solution}]
        data = Dataset.from_list(rows)
        prediction = json.dumps({"reasoning": "Done.", "solution": {"House 1": {"Name": "Alice"}, "House 2": {"Name": "Bob"}}})

        class Model:
            rank = 0

            def apply_chat_template(self, chat):
                return json.dumps(chat)

        self.assertEqual(old.ZeroEvalBenchmark().tasks, new.ZeroEvalBenchmark().tasks)
        artifacts = []
        configurations = []
        scores = []
        for benchmark_module, scorer_module in [(old, old_score), (new, new_score)]:
            benchmark_module.mapping_task_names = lambda name: (data, "id")
            benchmark_module.load_private_solutions = lambda: None
            scorer_module.private_solutions = {row["id"]: row["solution"] for row in rows}
            benchmark_module.zebra_grid_eval_model = scorer_module.eval_model
            benchmark = benchmark_module.ZeroEvalBenchmark(tasks=["zebra-grid"])

            def compute(model, instances):
                configurations.append([instance.args for instance in instances])
                return [prediction, "invalid"]

            benchmark.compute = compute
            generated = benchmark.generate_responses(Model())
            artifacts.append(json.loads(Path(generated["zebra-grid"]).read_text()))
            scores.append(benchmark.evaluate_responses(generated))

        self.assertEqual(configurations[0], configurations[1])
        self.assertEqual(artifacts[0], artifacts[1])
        self.assertEqual(scores[0], scores[1])
        self.assertEqual(set(scores[1]), {"zebra-grid", "zebra-grid_cell_acc", "zebra-grid_no_answer", "zebra-grid_reason_lens"})


if __name__ == "__main__":
    unittest.main()

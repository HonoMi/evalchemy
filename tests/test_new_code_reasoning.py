"""Offline protocol tests; no model, network, or benchmark data download required."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from eval.chat_benchmarks.code_reasoning_common import run_python, select_records, validate_prepared_records
from eval.chat_benchmarks.LiveCodeBenchTestOutput.scoring import check_output, extract_test_output
from eval.chat_benchmarks.BigOBench.scoring import aggregate_complexities, score_complexity
from eval.chat_benchmarks.CodeMindIER.scoring import score_ier
from eval.chat_benchmarks.USACOBronze.scoring import judge_solution

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_code_reasoning", ROOT / "scripts/prepare_code_reasoning_data.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class TestCodeProtocols(unittest.TestCase):
    def test_lcb_execution_equivalence_not_literal_matching(self):
        result = check_output("```python\nassert solve(9) == [1] * 3\n```", "[1, 1, 1]")
        self.assertTrue(result["correct"])
        self.assertFalse(check_output("assert solve(9) == [1, 2]", "[1, 1, 1]")["correct"])
        self.assertFalse(check_output("reasoning without a final assertion", "1")["correct"])

    def test_lcb_extracts_last_assertion_and_nested_values(self):
        text = "assert f(0) == 0\nReasoning\nassert f(1) == {'a': [1, True, None]}"
        self.assertEqual(extract_test_output(text), text.splitlines()[-1])
        self.assertTrue(check_output(text, '{"a": [1, true, null]}')["correct"])

    def test_lcb_invalid_gold_is_an_error(self):
        with self.assertRaises(json.JSONDecodeError):
            check_output("assert f(1) == 1", "invalid gold")

    def test_bigo_official_equality_and_extraction(self):
        self.assertTrue(score_complexity("<think>O(n)</think> O(m**2)", "o(n^2)")["correct"])
        self.assertFalse(score_complexity("O(n)", "o(n^2)")["correct"])
        self.assertFalse(score_complexity("I cannot determine it", "o(n)")["correct"])
        # Preserve the pinned upstream parser limitation on two real time records.
        self.assertFalse(score_complexity("O(n+m)log(n+m)", "O(n+m)log(n+m)")["correct"])

    def test_bigo_weights_classes_then_problems(self):
        rows = [
            {"dimension": "time", "problem_id": "a", "answer": "o(n)", "correct": [True]},
            {"dimension": "time", "problem_id": "a", "answer": "o(n)", "correct": [True]},
            {"dimension": "time", "problem_id": "a", "answer": "o(n^2)", "correct": [False]},
            {"dimension": "time", "problem_id": "b", "answer": "o(n)", "correct": [False]},
        ]
        scores = aggregate_complexities(rows)
        self.assertEqual(scores["complexity_prediction/time/pass_at_1"], 25.0)
        self.assertEqual(scores["complexity_prediction/time/best_at_1"], 50.0)
        self.assertEqual(scores["complexity_prediction/time/all_at_1"], 0.0)

    def test_codemind_preserves_official_text_protocol(self):
        self.assertTrue(score_ier('reasoning\n<<<Output>>>\n"hello world"\n[END-OF-RESPONSE]', "'helloworld'")["correct"])
        self.assertTrue(score_ier("<<<Output>>> [1, 2] [END-OF-RESPONSE]", "[1,2]")["correct"])
        self.assertFalse(score_ier("<<<Output>>> 1 + 1", "2")["correct"])

    def test_usaco_runs_all_tests_and_uses_exact_stripped_output(self):
        tests = [{"input": "2 3\n", "output": "5\n"}, {"input": "8 5\n", "output": "13\n"}]
        good = "```python\na,b=map(int,input().split()); print(a+b)\n```"
        self.assertTrue(judge_solution(good, tests, 2.0, 256)["correct"])
        wrong = judge_solution("```python\nprint(5)\n```", tests, 2.0, 256)
        self.assertFalse(wrong["correct"])
        self.assertEqual(wrong["first_failed_test"], 2)
        self.assertFalse(judge_solution("```python\nprint('1  2')\n```", [{"input": "", "output": "1 2"}], 2, 256)["correct"])

    def test_execution_timeout_and_missing_test_failure(self):
        self.assertEqual(run_python("while True: pass", timeout=0.2)["status"], "timeout")
        with self.assertRaises(ValueError):
            judge_solution("```python\nprint(1)\n```", [], 1, 256)

    def test_subset_selection_keeps_whole_problem_classes(self):
        rows = [{"id": "a1", "problem_id": "a"}, {"id": "b1", "problem_id": "b"},
                {"id": "a2", "problem_id": "a"}]
        self.assertEqual([row["id"] for row in select_records(rows, limit=1, group_key="problem_id")], ["a1", "a2"])
        with self.assertRaises(ValueError):
            select_records(rows, sample_ids=["missing"])
        with self.assertRaises(ValueError):
            select_records(rows, limit=0)

    def test_prepared_revision_mismatch_is_not_zero_accuracy(self):
        with self.assertRaises(ValueError):
            validate_prepared_records([{"provenance": {"benchmark": "USACO", "revision": "old"}}], "USACO", "new")

    def test_usaco_prepare_embeds_tests_and_rejects_missing_files(self):
        row = {"problem_id": "fixture", "problem_level": "bronze", "description": "Add numbers.",
               "num_tests": 1, "runtime_limit": 2, "memory_limit": 256}
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "fixture"
            folder.mkdir()
            (folder / "I.1").write_text("1 2\n")
            (folder / "O.1").write_text("3\n")
            records = prepare.prepare_usaco([row], directory)
            self.assertEqual(records[0]["tests"][0]["output"], "3\n")
            self.assertEqual(len(records[0]["provenance"]["tests_sha256"]), 64)
            (folder / "O.1").unlink()
            with self.assertRaises(FileNotFoundError):
                prepare.prepare_usaco([row], directory)

    def test_shared_runner_counts_independent_samples_and_imports_tasks(self):
        # Isolate protocol smoke tests from optional model-library versions.
        script = '''
import sys, types
from types import SimpleNamespace
task = types.ModuleType("eval.task")
class Base:
    def __init__(self, logger=None, system_instruction=None): self.system_instruction = system_instruction
    def _prepare_messages(self, messages, model): return messages[-1]["content"]
    def compute(self, model, instances): return model.generate_until(instances)
task.BaseBenchmark = Base
sys.modules["eval.task"] = task
instance_module = types.ModuleType("lm_eval.api.instance")
class Instance:
    def __init__(self, request_type, doc, arguments, idx):
        self.args, self.doc, self.idx = arguments, doc, idx
instance_module.Instance = Instance
sys.modules["lm_eval.api.instance"] = instance_module
from eval.chat_benchmarks.LiveCodeBenchTestOutput.eval_instruct import LiveCodeBenchTestOutputBenchmark, prepare_record
from eval.chat_benchmarks.BigOBench.eval_instruct import BigOBenchBenchmark
from eval.chat_benchmarks.CodeMindIER.eval_instruct import CodeMindIERBenchmark
from eval.chat_benchmarks.USACOBronze.eval_instruct import USACOBronzeBenchmark
from eval.chat_benchmarks.code_reasoning_benchmark import CodeReasoningBenchmark
for cls in [LiveCodeBenchTestOutputBenchmark, BigOBenchBenchmark, CodeMindIERBenchmark, USACOBronzeBenchmark]:
    cls()
row = prepare_record(dict(question_id="q",test_id=1,question_content="Sum.",starter_code="def f(x): pass",
    test='[{"input":"1\\\\n2","output":"3"}]',contest_date="2024-01-01",difficulty="easy"))
assert row["id"] == "q:1" and row["answer"] == "3"
class Tiny(CodeReasoningBenchmark):
    def load_questions(self): return [{"id":"a","prompt":"a"},{"id":"b","prompt":"b"}]
    def score_response(self, row, output): return {"correct":output=="yes"}
class Model:
    rank=0
    def __init__(self): self.calls=[]
    def generate_until(self, instances):
        self.calls.append([instance.args[1]["seed"][0] for instance in instances])
        return ["yes","no"] if len(self.calls)==1 else ["no","yes"]
model=Model(); task=Tiny(n_repeat=2,temperature=.7)
result=task.evaluate_responses(task.generate_responses(model))
assert result["accuracy_avg"]==.5
assert result["examples"][0]["correct"]==[True,False]
assert model.calls==[[0,0],[1,1]]
'''
        environment = dict(os.environ, PYTHONPATH=str(ROOT))
        completed = subprocess.run([sys.executable, "-c", script], env=environment, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()

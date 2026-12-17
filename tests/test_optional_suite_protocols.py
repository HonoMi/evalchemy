"""CPU-only tests for opt-in suite protocols.

Benchmark class/function AST nodes execute unchanged. Imports and unrelated
module startup are omitted so vLLM, GPU cleanup, model loading and external code
execution are not required. A minimal BaseBenchmark/Instance and deterministic
model stand in for inference; symbolic scorers use literal fixture equality.
Filesystem IO, selection, repetition accounting and subset aggregation run for
real. LCB downloads/deserialization and BigCodeBench execution are explicit mocks.
"""

import ast
import copy
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import itertools
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import traceback
import types
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.answer_extraction import normalize_generation_text, parse_boxed_scalar
from eval.sample_selection import select_examples


class _Instance:
    def __init__(self, request_type, doc, arguments, idx):
        self.request_type, self.doc, self.args, self.idx = request_type, doc, arguments, idx


class _BaseBenchmark:
    def __init__(self, logger=None, system_instruction=None):
        self.logger = logger or logging.getLogger("optional_protocol_test")
        self.system_instruction = system_instruction

    def _prepare_messages(self, messages, model):
        return json.dumps(messages, sort_keys=True)

    def compute(self, model, instances):
        return model.generate_until(instances)


def _module(benchmark, filename="eval_instruct.py", legacy=False):
    relative = f"eval/chat_benchmarks/{benchmark}/{filename}"
    if legacy:
        source = subprocess.check_output(
            ["git", "show", f"11b256d:{relative}"], cwd=ROOT,
            text=True, stderr=subprocess.DEVNULL,
        )
    else:
        source = (ROOT / relative).read_text()
    tree = ast.parse(source)
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.Assign))]
    # Postponing annotations removes optional-model-library imports, while all
    # executable benchmark method bodies and their constructor defaults stay intact.
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = types.ModuleType(f"_optional_test_{benchmark}_{filename.replace('.', '_')}")
    module.__dict__.update(
        BaseBenchmark=_BaseBenchmark, Instance=_Instance, LM=object,
        json=json, logging=logging, np=np, os=os, tempfile=tempfile,
        traceback=traceback, random=random, re=re, itertools=itertools,
        copy=copy, date=date, Counter=Counter, defaultdict=defaultdict,
        ThreadPoolExecutor=ThreadPoolExecutor, as_completed=as_completed,
        select_examples=select_examples,
        normalize_generation_text=normalize_generation_text,
        parse_boxed_scalar=parse_boxed_scalar,
        is_equiv=lambda a, b: str(a) == str(b),
        get_multiple_choice_answer=parse_boxed_scalar,
        parse_answer=lambda value: (str(value), None),
        check_answers=lambda a, b: str(a) == str(b),
        extract_answer=lambda text, *args: (parse_boxed_scalar(text), None),
        has_code=lambda text: [],
        tqdm=lambda items, **kwargs: items,
    )
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), relative, "exec"), module.__dict__)
    module.cleanup_resources = Mock()  # Never initialize or tear down GPU state.
    return module


class _Rows:
    """The small Dataset operations needed by LCB, without worker processes."""
    def __init__(self, rows):
        self.rows = list(rows)
        self.column_names = list(self.rows[0]) if self.rows else []

    def __len__(self):
        return len(self.rows)

    def filter(self, predicate):
        return _Rows([row for row in self.rows if predicate(row)])

    def shard(self, num_shards, index):
        return _Rows(self.rows[index::num_shards])

    def map(self, function, num_proc=None, remove_columns=None):
        return _Rows([
            {**{key: value for key, value in row.items() if key not in (remove_columns or [])}, **function(row)}
            for row in self.rows
        ])


class RepeatProtocolTests(unittest.TestCase):
    CASES = [("AIME24", "AIME24Benchmark", 1), ("AIME25", "AIME25Benchmark", 1),
             ("GPQADiamond", "GPQADiamondBenchmark", 3), ("HMMT", "HMMTBenchmark", 10)]

    def _exercise(self, name, class_name, kwargs):
        module = _module(name)
        benchmark = getattr(module, class_name)(**kwargs)
        examples = [{"id": str(i), "problem": f"Question {i}", "expected_answer": str(42 + i),
                     "answer": str(42 + i), "Question": f"Question {i}",
                     "Correct Answer": "yes", "Incorrect Answer 1": "no", "Incorrect Answer 2": "maybe",
                     "Incorrect Answer 3": "unknown"} for i in range(2)]
        benchmark.load_questions = lambda: copy.deepcopy(examples)
        batches = []
        schedule = [{0, 1}, {0}, set(), {1}]

        class Model:
            rank = 0

            def generate_until(self, instances):
                batches.append(instances)
                outputs = []
                for item in instances:
                    gold = item.doc["answer"] if name in {"GPQADiamond", "HMMT"} else item.doc["expected_answer"]
                    answer = gold if item.idx in schedule[item.repeat_idx % 4] else "WRONG"
                    outputs.append("\\boxed{" + answer + "}")
                return outputs

        result = benchmark.evaluate_responses(benchmark.generate_responses(Model()))
        n = benchmark.n_repeat
        solved = [len(schedule[i % 4]) for i in range(n)]
        accuracies = [value / 2 for value in solved]
        expected_mean = sum(accuracies) / n
        expected_stderr = math.sqrt(sum((value - expected_mean) ** 2 for value in accuracies) / n) / math.sqrt(n)
        self.assertEqual(len(batches), n)
        for repeat_index, batch in enumerate(batches):
            self.assertEqual(len(batch), 2)
            self.assertEqual([item.repeat_idx for item in batch], [repeat_index] * 2)
            self.assertEqual(batch[0].args[1]["seed"], [s + repeat_index for s in benchmark.seed])
        self.assertEqual(result["num_repeat"], n)
        self.assertEqual(result["num_total"], 2)
        self.assertEqual([row["num_solved"] for row in result["run_stats"]], solved)
        self.assertAlmostEqual(result["accuracy_avg"], expected_mean)
        self.assertAlmostEqual(result["accuracy_std_err"], expected_stderr)
        for example in result["examples"]:
            self.assertEqual(len(example["model_outputs"]), n)
            self.assertEqual(len(example["model_answers"]), n)
        return benchmark

    def test_legacy_repeat_defaults_and_accounting(self):
        for name, cls, default in self.CASES:
            with self.subTest(benchmark=name):
                self.assertEqual(self._exercise(name, cls, {}).n_repeat, default)

    def test_repeat_override_accounts_for_every_independent_request(self):
        for name, cls, _ in self.CASES:
            with self.subTest(benchmark=name):
                self.assertEqual(self._exercise(name, cls, {"n_repeat": 4}).n_repeat, 4)

    def test_invalid_repeat_counts_are_rejected(self):
        for name, cls, _ in self.CASES:
            benchmark_class = getattr(_module(name), cls)
            for n_repeat in [0, -1, True, 1.5]:
                with self.subTest(benchmark=name, value=n_repeat), self.assertRaises(ValueError):
                    benchmark_class(n_repeat=n_repeat)


class SubsetProtocolTests(unittest.TestCase):
    def test_math500_default_order_and_deterministic_subset(self):
        module = _module("MATH500")
        rows = [{"id": str(i), "problem": str(i), "answer": str(i)} for i in range(12)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "math.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            self.assertEqual(module.MATH500Benchmark(data_file=str(path)).load_questions(), rows)
            subset = module.MATH500Benchmark(data_file=str(path), limit=4, selection_seed=9).load_questions()
            self.assertEqual(len(subset), 4)
            path.write_text("\n".join(json.dumps(row) for row in reversed(rows)))
            self.assertEqual(module.MATH500Benchmark(data_file=str(path), limit=4, selection_seed=9).load_questions(), subset)

    def test_crux_generation_and_evaluation_use_the_same_subset(self):
        module = _module("CruxEval")
        rows = [{"id": f"sample_{i}", "code": "def f(x): return x+1", "input": str(i), "output": str(i+1)} for i in range(8)]
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "cruxeval.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
            for kwargs in [{}, {"limit": 3, "selection_seed": 5}]:
                with self.subTest(kwargs=kwargs):
                    benchmark = module.CruxEvalBenchmark(data_dir=folder, **kwargs)
                    generated_ids, scored_ids = [], []

                    class Model:
                        rank = 0

                        def generate_until(self, instances):
                            generated_ids.append([item.doc["id"] for item in instances])
                            return ["assert f(1) == 2"] * len(instances)

                    def evaluate_generations(input_file, mode, examples, tmp_dir):
                        source_ids = [row["id"] for row in examples]
                        output_ids = [json.loads(line)["task_id"] for line in Path(input_file).read_text().splitlines()]
                        self.assertEqual(source_ids, output_ids)
                        scored_ids.append(source_ids)
                        return {"pass@1": 0.5}, []

                    module.evaluate_generations = Mock(side_effect=evaluate_generations)
                    result = benchmark.evaluate_responses(benchmark.generate_responses(Model()))
                    self.assertEqual(generated_ids, scored_ids)
                    self.assertEqual(generated_ids[0], generated_ids[1])
                    self.assertEqual(len(generated_ids[0]), kwargs.get("limit", len(rows)))
                    if not kwargs:
                        self.assertEqual(generated_ids[0], [row["id"] for row in rows])
                    self.assertEqual(result["input_pass@1"], 0.5)
                    self.assertEqual(result["output_pass@1"], 0.5)


class LiveCodeBenchWindowTests(unittest.TestCase):
    def _module_with_rows(self, legacy=False):
        module = _module("LiveCodeBenchv5_official", legacy=legacy)
        dates = ["2024-07-31", "2024-08-01", "2024-11-01", "2025-01-31", "2025-02-01", "2025-06-01"]
        rows = [{"question_id": day, "contest_date": day + "T00:00:00", "private_test_cases": "encoded"} for day in dates]
        module.load_dataset = Mock(return_value={"test": _Rows(rows)})
        module.translate_private_test_cases = Mock(return_value=[])
        module.map_to_example = lambda row: {"id": row["question_id"]}
        module.concatenate_datasets = lambda shards: _Rows(itertools.chain.from_iterable(shard.rows for shard in shards))
        return module

    def test_default_legacy_month_filter_and_dataset_request_are_preserved(self):
        current = self._module_with_rows()
        try:
            old = self._module_with_rows(legacy=True)
        except subprocess.CalledProcessError:
            self.skipTest("Snapshot 11b256d is unavailable")
        now = current.LiveCodeBenchV5OfficialBenchmark().load_questions()
        before = old.LiveCodeBenchV5OfficialBenchmark().load_questions()
        self.assertEqual(now.rows, before.rows)
        self.assertEqual({row["id"] for row in now.rows}, {"2024-08-01", "2024-11-01", "2025-01-31"})
        self.assertEqual(current.load_dataset.call_args, old.load_dataset.call_args)

    def test_explicit_window_is_inclusive_and_can_extend_beyond_old_months(self):
        module = self._module_with_rows()
        benchmark = module.LiveCodeBenchV5OfficialBenchmark(start_date="2025-01-31", end_date="2025-02-01",
                                                           revision="pinned-revision", release_tag="release_v6", n_repeat=2)
        rows = benchmark.load_questions().rows
        self.assertEqual({row["id"] for row in rows}, {"2025-01-31", "2025-02-01"})
        self.assertEqual(module.load_dataset.call_args.kwargs["revision"], "pinned-revision")
        self.assertEqual(module.load_dataset.call_args.kwargs["version_tag"], "release_v6")
        self.assertEqual(benchmark.n_repeat, 2)

    def test_open_ended_window_and_invalid_empty_windows(self):
        module = self._module_with_rows()
        rows = module.LiveCodeBenchV5OfficialBenchmark(start_date="2025-02-01").load_questions().rows
        self.assertEqual({row["id"] for row in rows}, {"2025-02-01", "2025-06-01"})
        for kwargs in [{"start_date": "2025-03-01", "end_date": "2025-02-01"}, {"start_date": "invalid"}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                module.LiveCodeBenchV5OfficialBenchmark(**kwargs)
        with self.assertRaisesRegex(ValueError, "No LiveCodeBench"):
            module.LiveCodeBenchV5OfficialBenchmark(start_date="2026-01-01").load_questions()


class BigCodeBenchHardTests(unittest.TestCase):
    def _fixture(self, folder, report_hard=True):
        module = _module("BigCodeBench")
        rows = [{"task_id": f"BigCodeBench/{i}", "prompt": f"Solve problem {i}"} for i in range(3)]
        (Path(folder) / "BigCodeBench-instruct.json").write_text(json.dumps(rows))
        (Path(folder) / "BigCodeBench-instruct-hard.json").write_text(json.dumps(rows[1:]))
        module.code_extract = lambda text: text
        benchmark = module.BigCodeBenchBenchmark(data_dir=folder, prompt_types=["instruct"], report_hard=report_hard)
        calls = []

        class Model:
            rank = 0

            def generate_until(self, instances):
                calls.append([item.doc["task_id"] for item in instances])
                return [f"# completion {i}" for i in range(len(instances))]

        return module, benchmark, Model(), calls, rows

    def test_hard_metrics_reuse_one_full_generation_and_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            module, benchmark, model, calls, rows = self._fixture(folder)
            details = {row["task_id"]: [{"passed": i != 2}] for i, row in enumerate(rows)}
            module.evaluate_functional_correctness = Mock(return_value=({"pass@1": 2/3}, details))
            generated = benchmark.generate_responses(model)
            self.assertNotIn("instruct-hard", generated)
            result = benchmark.evaluate_responses(generated)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0], [row["task_id"] for row in rows])
            module.evaluate_functional_correctness.assert_called_once()
            self.assertTrue(module.evaluate_functional_correctness.call_args.kwargs["return_details"])
            self.assertEqual(result["instruct_pass@1"], 2/3)
            self.assertEqual(result["instruct-hard_pass@1"], 0.5)
            self.assertEqual([row["passed"] for row in result["instruct_examples"]], [True, True, False])

    def test_missing_hard_sample_is_an_error_not_a_partial_score(self):
        with tempfile.TemporaryDirectory() as folder:
            module, benchmark, model, _, rows = self._fixture(folder)
            details = {rows[0]["task_id"]: [{"passed": True}], rows[1]["task_id"]: [{"passed": True}]}
            module.evaluate_functional_correctness = Mock(return_value=({"pass@1": 1.0}, details))
            generated = benchmark.generate_responses(model)
            try:
                with self.assertRaisesRegex(ValueError, "Hard subset is incomplete"):
                    benchmark.evaluate_responses(generated)
            finally:
                generated["temp_dir_obj"].cleanup()

    def test_missing_generated_file_fails_with_report_hard(self):
        with tempfile.TemporaryDirectory() as folder:
            _, benchmark, _, _, _ = self._fixture(folder)
            temporary = tempfile.TemporaryDirectory()
            try:
                with self.assertRaises(FileNotFoundError):
                    benchmark.evaluate_responses({"temp_dir_obj": temporary})
            finally:
                temporary.cleanup()

    def test_default_prompt_types_and_result_shape_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            module, benchmark, model, _, _ = self._fixture(folder, report_hard=False)
            self.assertEqual(module.BigCodeBenchBenchmark(data_dir=folder).prompt_types,
                             ["instruct", "complete", "instruct-hard", "complete-hard"])
            module.evaluate_functional_correctness = Mock(return_value={"pass@1": 0.5})
            result = benchmark.evaluate_responses(benchmark.generate_responses(model))
            self.assertEqual(result, {"instruct_pass@1": 0.5})
            self.assertFalse(module.evaluate_functional_correctness.call_args.kwargs["return_details"])

    def test_functional_scorer_details_preserve_default_return_value(self):
        module = _module("BigCodeBench", filename="evaluation.py")
        rows = [{"task_id": "a", "generation": "ok"}, {"task_id": "b", "generation": "bad"}]
        module.read_dataset = Mock(return_value={row["task_id"]: row for row in rows})
        module.stream_jsonl_all = Mock(side_effect=lambda _: copy.deepcopy(rows))
        module.process_humaneval_test = Mock(return_value="fixture-test")
        module.check_correctness = lambda task_id, sample, lang, timeout, tmp_dir, completion_id, safe_mode: {
            "task_id": task_id, "completion_id": completion_id, "passed": sample["generation"] == "ok",
        }
        default = module.evaluate_functional_correctness(input_file="fixture", n_workers=1)
        extended, details = module.evaluate_functional_correctness(input_file="fixture", n_workers=1, return_details=True)
        self.assertEqual(default, {"pass@1": 0.5})
        self.assertEqual(extended, default)
        self.assertEqual(set(details), {"a", "b"})
        self.assertTrue(details["a"][0]["passed"])
        self.assertFalse(details["b"][0]["passed"])


if __name__ == "__main__":
    unittest.main()

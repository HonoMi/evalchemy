"""Regression tests for the same JSON representation in previews and saved results."""

import ast
from contextlib import contextmanager, redirect_stdout
import io
import json
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from sympy import Integer, Rational, sqrt
from lm_eval.utils import handle_non_serializable

from eval.eval_tracker import DCEvaluationTracker
from eval.serialization import handle_non_serializable_extended


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def integer_conversion_limit(limit):
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(limit)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(previous)


def output_handler():
    # Execute the actual CLI output function without importing model backends.
    tree = ast.parse((ROOT / 'eval/eval.py').read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == 'handle_evaluation_output')
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    namespace = dict(json=json, handle_non_serializable_extended=handle_non_serializable_extended,
                     logger=logging.getLogger('serialization_test'))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, function], type_ignores=[])),
                 'eval/eval.py', 'exec'), namespace)
    return namespace['handle_evaluation_output']


class ResultSerializationTests(unittest.TestCase):
    def test_normal_values_keep_original_representation(self):
        values = [None, True, 3, .25, 'text', {'key': [1, 2]}, np.int32(4), np.int64(5),
                  np.float32(.5), {'only'}, Integer(42), Rational(1, 3), sqrt(2)]
        for value in values:
            with self.subTest(type=type(value).__name__):
                self.assertEqual(
                    json.dumps(value, default=handle_non_serializable_extended),
                    json.dumps(value, default=handle_non_serializable),
                )

    def test_huge_symbolic_answers_are_bounded_without_changing_global_limit(self):
        with integer_conversion_limit(4300):
            values = [Integer(10) ** 6000, Rational(1, 10 ** 5818 + 1),
                      Rational(10 ** 5818 + 1, 10 ** 5818 + 3)]
            for value in values:
                with self.subTest(type=type(value).__name__):
                    with self.assertRaises(ValueError):
                        json.dumps(value, default=handle_non_serializable)
                    result = json.loads(json.dumps(value, default=handle_non_serializable_extended))
                    self.assertRegex(result, r'^<(Integer|Rational) .*digits>$')
                    self.assertLess(len(result), 80)
                    self.assertEqual(sys.get_int_max_str_digits(), 4300)

    def test_python_guard_below_previous_bit_cap_is_also_supported(self):
        for limit, exponent in [(4300, 4300), (640, 700)]:
            with self.subTest(limit=limit), integer_conversion_limit(limit):
                for value in (Integer(10) ** exponent, Rational(1, 10 ** exponent + 1)):
                    result = json.loads(json.dumps(value, default=handle_non_serializable_extended))
                    self.assertTrue(result.startswith(('<Integer ', '<Rational ')))
                    self.assertEqual(sys.get_int_max_str_digits(), limit)

    def test_cli_preview_and_real_tracker_save_the_same_completed_result(self):
        giant_answer = Rational(10 ** 5818 + 1, 10 ** 5818 + 3)
        output = r'Generated reasoning and final answer: \boxed{(10^{5818}+1)/(10^{5818}+3)}'
        results = {'results': {'HMMT': {
            'examples': [{'model_outputs': [output], 'model_answers': [giant_answer], 'label': [False]}],
            'accuracy_avg': np.float64(0), 'num_total': 1, 'num_repeat': 1,
        }}, 'config': {'batch_sizes': []}}
        args = SimpleNamespace(log_samples=False, show_config=True, use_database=False,
                               model='fixture', model_args='', gen_kwargs=None, limit=None,
                               num_fewshot=0, annotator_model=None, batch_size='auto')
        with tempfile.TemporaryDirectory() as folder, integer_conversion_limit(4300):
            tracker = DCEvaluationTracker(output_path=folder)
            tracker.general_config_tracker.model_name_sanitized = 'fixture'
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                output_handler()(results, args, tracker)
            preview = json.loads(stdout.getvalue())
            files = list(Path(folder).glob('fixture/results_*.json'))
            self.assertEqual(len(files), 1, 'Completed evaluation must produce its result file')
            saved = json.loads(files[0].read_text())
            self.assertEqual(saved['results'], preview['results'])
            self.assertEqual(saved['results']['HMMT']['accuracy_avg'], 0)
            example = saved['results']['HMMT']['examples'][0]
            self.assertEqual(example['model_outputs'], [output])
            self.assertEqual(example['label'], [False])
            self.assertTrue(example['model_answers'][0].startswith('<Rational '))
            self.assertIs(results['results']['HMMT']['examples'][0]['model_answers'][0], giant_answer)
            self.assertEqual(saved['task_hashes'], {})
            self.assertEqual(saved['model_name_sanitized'], 'fixture')


if __name__ == '__main__':
    unittest.main()

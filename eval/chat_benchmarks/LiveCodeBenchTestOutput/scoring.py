"""LCB assertion extraction and execution-equivalent output checking.

Adapted from LiveCodeBench/LiveCodeBench at
28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24, evaluation/
compute_test_output_prediction_metrics.py and utils/extraction_utils.py.
See LICENSE.upstream.
"""
import ast
import json

from eval.chat_benchmarks.code_reasoning_common import run_python


def extract_test_output(output):
    lines = output.split("\n")
    assertions = [index for index, line in enumerate(lines) if line.startswith("assert")]
    if assertions:
        return lines[assertions[-1]]
    python_fences = [index for index, line in enumerate(lines) if "```python" in line or "```Python" in line]
    fences = [index for index, line in enumerate(lines) if "```" in line]
    if python_fences:
        start = python_fences[0]
        fences = [start] + [index for index in fences if index > start]
    return "\n".join(lines[fences[0] + 1:fences[1]]) if len(fences) >= 2 else ""


def assertion_rhs(statement):
    try:
        tree = ast.parse(statement, mode="exec")
    except SyntaxError:
        return "Invalid syntax"
    if not tree.body:
        return "Empty statement"
    if not isinstance(tree.body[0], ast.Assert):
        return "Not an assert statement"
    comparison = tree.body[0].test
    if not isinstance(comparison, ast.Compare) or not isinstance(comparison.ops[0], ast.Eq):
        return "Not an equality assertion"
    return ast.get_source_segment(statement, comparison.comparators[0])


def check_output(output, expected_output, timeout=3.0):
    # Invalid reference data is a dataset error, not a model failure.
    json.loads(expected_output)
    extracted = extract_test_output(output)
    if len(extracted.splitlines()) > 1:
        for line in extracted.splitlines():
            if not line.startswith("#") and "assert" in line:
                extracted = line
                break
    extracted = extracted.strip()
    expression = str(assertion_rhs(extracted)) if "assert" in extracted else extracted
    # Upstream deliberately uses eval, accepting e.g. [1] * 3 as equivalent.
    # Keep that behavior in a bounded child interpreter, never in the evaluator.
    program = (
        "import json\n"
        f"prediction = eval({expression!r})\n"
        f"expected = json.loads({expected_output!r})\n"
        "print('__LCB_RESULT__' + json.dumps(bool(prediction == expected)))\n"
    )
    execution = run_python(program, timeout=timeout)
    correct = execution["status"] == "completed" and execution["stdout"].splitlines()[-1:] == ["__LCB_RESULT__true"]
    return {"correct": correct, "prediction": extracted, "execution_status": execution["status"]}


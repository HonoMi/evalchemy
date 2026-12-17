import re

from eval.chat_benchmarks.code_reasoning_common import run_python


def extract_solution(output):
    matches = re.findall(r"```(?:python|py)?\s*\n(.*?)```", output, flags=re.DOTALL | re.IGNORECASE)
    return matches[-1].strip() if matches else ""


def judge_solution(output, tests, runtime_limit, memory_limit, timeout=None):
    if not tests:
        raise ValueError("USACO problems require nonempty official tests")
    code = extract_solution(output)
    if not code:
        return {"correct": False, "prediction": "", "status": "no_code", "num_tests": len(tests)}
    for index, test in enumerate(tests):
        execution = run_python(code, stdin=test["input"],
                               timeout=runtime_limit if timeout is None else timeout,
                               memory_mb=memory_limit)
        if execution["status"] != "completed" or execution["stdout"].strip() != test["output"].strip():
            return {"correct": False, "prediction": code,
                    "status": execution["status"] if execution["status"] != "completed" else "wrong_answer",
                    "first_failed_test": index + 1, "num_tests": len(tests)}
    return {"correct": True, "prediction": code, "status": "accepted", "num_tests": len(tests)}


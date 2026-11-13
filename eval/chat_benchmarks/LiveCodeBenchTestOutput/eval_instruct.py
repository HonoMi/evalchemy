import ast
from datetime import date
import json

from eval.chat_benchmarks.code_reasoning_benchmark import CodeReasoningBenchmark
from eval.chat_benchmarks.code_reasoning_common import read_jsonl, file_sha256
from .scoring import check_output

DATASET_REVISION = "6f3ac40bbecf81eba15899139d279b077f2816fd"
SYSTEM_PROMPT = (
    "You are a helpful programming assistant and an expert Python programmer."
    " You are helping a user to write a test case to help to check the correctness of the function."
    " The user has written a input for the testcase. You will calculate the output of the testcase and"
    " write the whole assertion statement in the markdown code block with the correct output."
)


def prepare_record(row, revision=DATASET_REVISION):
    tests = json.loads(row["test"]) if isinstance(row["test"], str) else row["test"]
    if len(tests) != 1:
        raise ValueError("LCB test-output rows must contain exactly one test")
    functions = [node.name for node in ast.walk(ast.parse(row["starter_code"])) if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1:
        raise ValueError("LCB starter code must define exactly one function")
    test = tests[0]
    json.loads(test["output"])
    arguments = ", ".join(test["input"].split("\n"))
    prompt = (
        f"Problem:\n{row['question_content']}Function:\n```\n{row['starter_code']}\n```\n"
        f"Please complete the following test case:\n\n```\nassert {functions[0]}({arguments}) == # TODO\n```\n"
    )
    return {
        "id": f"{row['question_id']}:{row['test_id']}", "problem_id": str(row["question_id"]),
        "prompt": prompt, "answer": test["output"],
        "contest_date": str(row["contest_date"])[:10], "difficulty": row["difficulty"],
        "provenance": {"dataset": "livecodebench/test_generation", "revision": revision,
                       "scenario": "testoutputprediction", "prompt_variant": "generic_chat",
                       "scorer_revision": "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"},
    }


class LiveCodeBenchTestOutputBenchmark(CodeReasoningBenchmark):
    def __init__(self, dataset_path=None, revision=DATASET_REVISION, start_date=None, end_date=None,
                 timeout=3.0, limit=None, sample_ids=None, n_repeat=1, max_tokens=4096,
                 temperature=0.0, seed=None, debug=False, logger=None, system_instruction=None):
        super().__init__(limit=limit, sample_ids=sample_ids, n_repeat=n_repeat, max_tokens=max_tokens,
                         temperature=temperature, seed=seed, debug=debug, logger=logger,
                         system_instruction=system_instruction)
        self.dataset_path, self.revision = dataset_path, revision
        self.start_date, self.end_date, self.timeout = start_date, end_date, timeout
        for value in (start_date, end_date):
            if value is not None:
                date.fromisoformat(value)
        if start_date and end_date and start_date > end_date:
            raise ValueError("start_date must be <= end_date")

    def load_questions(self):
        if self.dataset_path:
            rows = read_jsonl(self.dataset_path)
        else:
            from datasets import load_dataset
            rows = load_dataset("livecodebench/test_generation", split="test", revision=self.revision)
        records = [prepare_record(dict(row), self.revision) for row in rows]
        if self.dataset_path:
            fingerprint = file_sha256(self.dataset_path)
            for row in records:
                row["provenance"]["local_file_sha256"] = fingerprint
        return [row for row in records
                if (self.start_date is None or row["contest_date"] >= self.start_date)
                and (self.end_date is None or row["contest_date"] <= self.end_date)]

    def get_messages(self, example):
        # A configured system instruction replaces the official default.
        messages = [] if self.system_instruction else [{"role": "system", "content": SYSTEM_PROMPT}]
        return messages + [{"role": "user", "content": example["prompt"]}]

    def score_response(self, example, output):
        return check_output(output, example["answer"], timeout=self.timeout)

    def evaluate_responses(self, results):
        result = super().evaluate_responses(results)
        if result is not None:
            result["pass@1"] = result["accuracy_avg"]
            result["num_questions"] = len({row["problem_id"] for row in result["examples"]})
            result["evaluation_config"] = {"start_date": self.start_date, "end_date": self.end_date,
                                           "timeout": self.timeout}
        return result

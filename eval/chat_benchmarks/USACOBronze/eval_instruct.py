from pathlib import Path

from eval.chat_benchmarks.code_reasoning_benchmark import CodeReasoningBenchmark
from eval.chat_benchmarks.code_reasoning_common import read_jsonl, validate_prepared_records
from .scoring import judge_solution

SOURCE_REVISION = "46f18c8eebaa34c42b0ac1556562a2b52289d383"


class USACOBronzeBenchmark(CodeReasoningBenchmark):
    def __init__(self, dataset_path=None, revision=SOURCE_REVISION, timeout=None,
                 limit=None, sample_ids=None, n_repeat=1, max_tokens=4096,
                 temperature=0.0, seed=None, debug=False, logger=None, system_instruction=None):
        super().__init__(limit=limit, sample_ids=sample_ids, n_repeat=n_repeat, max_tokens=max_tokens,
                         temperature=temperature, seed=seed, debug=debug, logger=logger,
                         system_instruction=system_instruction)
        self.dataset_path = dataset_path or "data/code_reasoning/USACOBronze.jsonl"
        self.revision, self.timeout = revision, timeout

    def load_questions(self):
        if not Path(self.dataset_path).is_file():
            raise FileNotFoundError(f"{self.dataset_path}: prepare the official USACO data with scripts/prepare_code_reasoning_data.py usaco")
        rows = read_jsonl(self.dataset_path)
        validate_prepared_records(rows, "USACO", self.revision, "usaco307")
        for row in rows:
            if row.get("problem_level") != "bronze" or not row.get("tests"):
                raise ValueError("USACOBronze requires bronze problems with official tests")
            if len(row["tests"]) != row["num_tests"]:
                raise ValueError(f"Incomplete tests for {row['id']}")
            if row["runtime_limit"] <= 0 or row["memory_limit"] <= 0:
                raise ValueError(f"Invalid execution limits for {row['id']}")
        return rows

    def score_response(self, example, output):
        return judge_solution(output, example["tests"], example["runtime_limit"],
                              example["memory_limit"], timeout=self.timeout)

    def evaluate_responses(self, results):
        result = super().evaluate_responses(results)
        if result is not None:
            result["pass@1"] = result["accuracy_avg"]
            result["evaluation_config"] = {"timeout_override": self.timeout,
                                           "output_comparison": "stdout.strip() == expected.strip()"}
        return result

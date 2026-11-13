import json
from pathlib import Path
from statistics import mean

from eval.chat_benchmarks.code_reasoning_benchmark import CodeReasoningBenchmark
from eval.chat_benchmarks.code_reasoning_common import file_sha256
from .scoring import aggregate_complexities, score_complexity

DATASET_REVISION = "4eaa570861b819eded824ac7f4e5e70f7a63c008"
PROMPTS = json.loads(Path(__file__).with_name("prompts.json").read_text(encoding="utf-8"))


def prepare_record(row, dimension, revision=DATASET_REVISION):
    tests = row.get("tests", {})
    if not tests.get("public_tests"):
        return None  # Upstream batch_preprocess retains only problems with public tests.
    return {
        "id": f"{dimension}:{row['problem_id']}:{row['solution_id']}",
        "problem_id": str(row["problem_id"]), "solution_id": str(row["solution_id"]),
        "problem_name": row["problem_name"], "dimension": dimension,
        "answer": row[f"{dimension}_complexity_inferred"],
        "prompt": PROMPTS[dimension].format(context=row["description"], code_content=row["solution_code"]),
        "provenance": {"dataset": "facebook/BigOBench", "revision": revision,
                       "scenario": "complexity_prediction", "prompt_variant": dimension,
                       "scorer_revision": "bf7fc2c1e03bd1bb25cc85d15efc734f09e474b9"},
    }


class BigOBenchBenchmark(CodeReasoningBenchmark):
    # All solutions/classes of selected problems stay together for official macro scores.
    selection_key = "problem_id"

    def __init__(self, dataset_path=None, revision=DATASET_REVISION, dimension="both",
                 limit=None, sample_ids=None, n_repeat=1, max_tokens=4096,
                 temperature=0.0, seed=None, debug=False, logger=None, system_instruction=None):
        super().__init__(limit=limit, sample_ids=sample_ids, n_repeat=n_repeat, max_tokens=max_tokens,
                         temperature=temperature, seed=seed, debug=debug, logger=logger,
                         system_instruction=system_instruction)
        if dimension not in {"time", "space", "both"}:
            raise ValueError("dimension must be time, space or both")
        self.dataset_path, self.revision, self.dimension = dataset_path, revision, dimension

    def load_questions(self):
        dimensions = ("time", "space") if self.dimension == "both" else (self.dimension,)
        records = []
        for dimension in dimensions:
            filename = f"{dimension}_complexity_test_set.jsonl"
            if self.dataset_path:
                path = Path(self.dataset_path) / filename
            else:
                from huggingface_hub import hf_hub_download
                path = hf_hub_download("facebook/BigOBench", filename=f"data/{filename}",
                                       repo_type="dataset", revision=self.revision)
            # Drop large test inputs immediately: prediction uses description/code only.
            fingerprint = file_sha256(path)
            with Path(path).open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        row = prepare_record(json.loads(line), dimension, self.revision)
                        if row is not None:
                            row["provenance"]["source_file_sha256"] = fingerprint
                            records.append(row)
        return records

    def score_response(self, example, output):
        return score_complexity(output, example["answer"])

    def evaluate_responses(self, results):
        result = super().evaluate_responses(results)
        if result is None:
            return None
        result["micro_accuracy_avg"] = result.pop("accuracy_avg")
        metrics = aggregate_complexities(result["examples"])
        result.update(metrics)
        result["accuracy_avg"] = mean(value / 100 for key, value in metrics.items() if key.endswith("/pass_at_1"))
        result["aggregation"] = "mean of dimension scores; each dimension uses class then problem macro average"
        return result

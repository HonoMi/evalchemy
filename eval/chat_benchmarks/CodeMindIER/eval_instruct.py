from pathlib import Path

from eval.chat_benchmarks.code_reasoning_benchmark import CodeReasoningBenchmark
from eval.chat_benchmarks.code_reasoning_common import read_jsonl, validate_prepared_records
from .scoring import score_ier

SOURCE_REVISION = "0bd420121e146472987e7da2e5f04185f0ed0cf2"


class CodeMindIERBenchmark(CodeReasoningBenchmark):
    def __init__(self, dataset_path=None, revision=SOURCE_REVISION, source_dataset="Avatar", language="Python",
                 limit=None, sample_ids=None, n_repeat=1, max_tokens=4096,
                 temperature=0.0, seed=None, debug=False, logger=None, system_instruction=None):
        super().__init__(limit=limit, sample_ids=sample_ids, n_repeat=n_repeat, max_tokens=max_tokens,
                         temperature=temperature, seed=seed, debug=debug, logger=logger,
                         system_instruction=system_instruction)
        if source_dataset not in {"Avatar", "humaneval", "cruxeval", "classeval"}:
            raise ValueError("source_dataset must be Avatar, humaneval, cruxeval or classeval")
        if language != "Python":
            raise ValueError("The pinned CodeMind release supplies these IER datasets in Python")
        self.dataset_path = dataset_path or f"data/code_reasoning/CodeMindIER-{source_dataset}.jsonl"
        self.revision, self.source_dataset, self.language = revision, source_dataset, language

    def load_questions(self):
        if not Path(self.dataset_path).is_file():
            raise FileNotFoundError(f"{self.dataset_path}: prepare pinned IER data with scripts/prepare_code_reasoning_data.py codemind")
        rows = read_jsonl(self.dataset_path)
        validate_prepared_records(rows, "CodeMindIER", self.revision, self.source_dataset)
        if any(row.get("language") != self.language for row in rows):
            raise ValueError("Prepared CodeMind language mismatch")
        return rows

    def score_response(self, example, output):
        return score_ier(output, example["answer"])

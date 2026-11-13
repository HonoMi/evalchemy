"""Shared generation and repeated-sample accounting for newly added code tasks."""

from statistics import mean

from eval.answer_extraction import normalize_generation_text
from eval.task import BaseBenchmark
from eval.chat_benchmarks.code_reasoning_common import select_records


class CodeReasoningBenchmark(BaseBenchmark):
    selection_key = "id"

    def __init__(self, *, limit=None, sample_ids=None, n_repeat=1, max_tokens=4096,
                 temperature=0.0, seed=None, debug=False, logger=None, system_instruction=None):
        super().__init__(logger=logger, system_instruction=system_instruction)
        if isinstance(n_repeat, bool) or int(n_repeat) != n_repeat or n_repeat < 1:
            raise ValueError("n_repeat must be a positive integer")
        self.limit = limit
        self.sample_ids = sample_ids
        self.n_repeat = int(n_repeat)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.seed = list(seed or [0, 1234, 1234, 1234])
        if len(self.seed) != 4:
            raise ValueError("seed must contain four integers")
        self.debug = debug

    def load_questions(self):
        raise NotImplementedError

    def get_messages(self, example):
        return [{"role": "user", "content": example["prompt"]}]

    def score_response(self, example, output):
        raise NotImplementedError

    def generate_responses(self, model):
        from lm_eval.api.instance import Instance

        examples = select_records(
            self.load_questions(), limit=min(self.limit or 2, 2) if self.debug else self.limit,
            sample_ids=self.sample_ids, group_key=self.selection_key,
        )
        for example in examples:
            example["model_outputs"] = []
        effective_generation_kwargs = []
        for repeat in range(self.n_repeat):
            instances = []
            for index, example in enumerate(examples):
                prompt = self._prepare_messages(self.get_messages(example), model)
                instance = Instance("generate_until", example, (prompt, {
                    "max_new_tokens": self.max_tokens,
                    "temperature": self.temperature,
                    "do_sample": self.temperature > 0,
                    "seed": [value + repeat for value in self.seed],
                }), index)
                instance.repeat_idx = repeat
                instance.metadata = {"problem_id": example["id"], "sample_id": repeat,
                                     "expected_answer": example.get("answer", "")}
                instances.append(instance)
            effective_generation_kwargs.append(dict(instances[0].args[1]))
            outputs = self.compute(model, instances)
            if model.rank == 0:
                if len(outputs) != len(examples):
                    raise RuntimeError("Model output count does not match evaluation records")
                for example, output in zip(examples, outputs):
                    example["model_outputs"].append(normalize_generation_text(output))
        if model.rank != 0:
            return None
        return {
            "examples": examples, "num_repeat": self.n_repeat,
            "selected_sample_ids": [row["id"] for row in examples],
            "selection_group_key": self.selection_key,
            "generation_config": {"n_repeat": self.n_repeat, "max_tokens": self.max_tokens,
                                  "temperature": self.temperature, "seed": self.seed},
            "effective_generation_kwargs": effective_generation_kwargs,
        }

    def evaluate_responses(self, results):
        if results is None:
            return None
        examples = results["examples"]
        if not examples:
            raise ValueError("Cannot score an empty evaluation")
        for example in examples:
            if len(example["model_outputs"]) != self.n_repeat:
                raise ValueError("Incorrect number of saved samples")
            example["sample_results"] = [self.score_response(example, output) for output in example["model_outputs"]]
            example["correct"] = [bool(item["correct"]) for item in example["sample_results"]]
        run_stats = [{
            "repetition": repeat + 1, "num_total": len(examples),
            "num_solved": sum(example["correct"][repeat] for example in examples),
            "accuracy": mean(example["correct"][repeat] for example in examples),
        } for repeat in range(self.n_repeat)]
        results.update({
            "num_total": len(examples), "num_repeat": self.n_repeat,
            "accuracy_avg": mean(row["accuracy"] for row in run_stats),
            "solved_avg": mean(row["num_solved"] for row in run_stats),
            "run_stats": run_stats,
        })
        return results

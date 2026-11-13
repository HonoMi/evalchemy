from argparse import Namespace
from dataclasses import dataclass
import os
import tempfile
from typing import List, Dict, Any, Optional, Tuple
import logging
import json

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from eval.answer_extraction import normalize_generation_text
from eval.chat_benchmarks.zeroeval.src.task_configs import prompt_generation
from eval.task import BaseBenchmark

from .src.unified_utils import mapping_task_names, save_outputs
from .src.evaluation.zebra_grid_eval import eval_model as zebra_grid_eval_model, load_private_solutions
from .src.evaluation.crux_eval import eval_model as crux_eval_model
from .src.evaluation.math_eval import eval_model as math_eval_model
from .src.suite_options import ZEBRA_PUBLIC_REVISION, select_dataset


@dataclass
class ZeroEvalConfig:
    # Dataset configuration
    start_index: int = 0
    end_index: int = -1


class ZeroEvalBenchmark(BaseBenchmark):
    """
    ZeroEval benchmark for a number of tasks and benchmarks.
    """

    def __init__(
        self,
        tasks: List[str] = ["zebra-grid", "numersense-v2", "crux", "math-l5"],
        config: Optional[ZeroEvalConfig] = None,
        max_tokens: Optional[int] = 4096,
        debug: bool = False,
        logger: Optional[logging.Logger] = None,
        system_instruction: Optional[str] = None,
        zebra_solution_source: str = "private",
        zebra_report_breakdown: bool = False,
        zebra_public_revision: str = ZEBRA_PUBLIC_REVISION,
        limit: Optional[int] = None,
        selection_seed: int = 0,
        sample_ids: Optional[List[str]] = None,
        selection_manifest_path: Optional[str] = None,
    ):
        super().__init__(logger, system_instruction=system_instruction)
        self.tasks = tasks
        self.config = config or ZeroEvalConfig()
        self.max_new_tokens = int(max_tokens) if max_tokens is not None else 4096
        self.debug = debug
        if zebra_solution_source not in ("private", "public"):
            raise ValueError("zebra_solution_source must be 'private' or 'public'")
        self.zebra_solution_source = zebra_solution_source
        self.zebra_report_breakdown = zebra_report_breakdown
        self.zebra_public_revision = zebra_public_revision
        self.limit = limit
        self.selection_seed = selection_seed
        self.sample_ids = sample_ids
        self.selection_manifest_path = selection_manifest_path
        self.dataset_manifest = {}
        self._zebra_public_solutions = {}

    def load_dataset(self, data_name: str) -> Tuple[List[str], List[str], List[Dict[str, Any]], Dict[str, Any]]:
        """
        Load dataset for ZeroEval tasks.
        """
        try:
            chat_history = []
            id_strs = []
            extracted_chats = []
            metadata = {}
            if data_name == "zebra-grid" and self.zebra_solution_source == "public":
                from datasets import load_dataset

                dataset = load_dataset(
                    "allenai/ZebraLogicBench", "grid_mode", split="test",
                    revision=self.zebra_public_revision,
                )
                id_name = "id"
                self._zebra_public_solutions = {
                    item["id"]: item["solution"] for item in dataset
                }
            else:
                dataset, id_name = mapping_task_names(data_name)

            dataset = select_dataset(
                dataset, id_name, self.limit, self.selection_seed, self.sample_ids
            )

            if self.debug:
                dataset = dataset.select(range(min(10, len(dataset))))
                self.logger.info(f"Debug mode: using {len(dataset)} examples")

            # Process each item
            prompt_generation_args = Namespace(run_name="")
            for ind, item in enumerate(dataset):
                id_strs.append(item.get(id_name, f"{data_name}#{ind}"))
                prompt = prompt_generation(data_name, item, prompt_generation_args)
                chat_history.append([prompt])
                extracted_chats.append([{"content": prompt, "role": "user"}])
                for key in item:
                    if key not in metadata:
                        metadata[key] = []
                    metadata[key].append(item[key])

            self.logger.info(f"Finished processing {data_name} dataset.")

            # Apply index limits
            if self.config.end_index < 0:
                self.config.end_index = len(id_strs)

            slice_range = slice(self.config.start_index, self.config.end_index)
            if self.zebra_solution_source == "public" or self.limit is not None or self.sample_ids is not None:
                self.dataset_manifest[data_name] = {
                    "sample_ids": id_strs[slice_range],
                    "selection_seed": self.selection_seed,
                    "source_revision": self.zebra_public_revision if data_name == "zebra-grid" and self.zebra_solution_source == "public" else None,
                    "solution_source": self.zebra_solution_source if data_name == "zebra-grid" else None,
                }
                if self.selection_manifest_path:
                    manifest_path = os.path.abspath(self.selection_manifest_path)
                    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
                    with open(manifest_path, "w") as manifest_file:
                        json.dump(self.dataset_manifest, manifest_file, indent=2)
            return (
                id_strs[slice_range],
                chat_history[slice_range],
                extracted_chats[slice_range],
                {k: v[slice_range] for k, v in metadata.items()},
            )

        except Exception as e:
            self.logger.error(f"Error loading dataset for task {data_name}: {e}")
            raise e

    def generate_responses(self, model: LM) -> Dict[str, Any]:
        """
        Generate responses for ZeroEval tasks.

        Args:
            model (LM): Language model instance

        Returns:
            Dict[str, Any]: Dictionary containing file paths and temporary directory
        """
        temp_dir_obj = tempfile.TemporaryDirectory()
        temp_dir = temp_dir_obj.name
        results = {}

        for task in self.tasks:
            self.logger.info(f"Generating responses for task: {task}")

            # Load data
            try:
                id_strs, chat_history, extracted_chats, metadata = self.load_dataset(task)
            except Exception as e:
                self.logger.error(f"Error loading data for task {task}: {e}")
                if self.zebra_solution_source == "public" or self.limit is not None or self.sample_ids is not None:
                    raise
                continue

            self.logger.info(f"Finished loading data for task {task}.")

            # Apply template
            model_inputs = [model.apply_chat_template(chat) for chat in extracted_chats]

            output_path = os.path.join(temp_dir, f"{task}.json")
            results[task] = output_path

            # Generate responses
            self.logger.info("Generating responses for Zero Eval...")
            all_instances = [
                Instance(
                    "generate_until",
                    None,
                    (
                        inputs,
                        {
                            "temperature": 0.0,
                            "max_new_tokens": self.max_new_tokens,
                            "do_sample": False,
                        },
                    ),
                    idx,
                )
                for idx, inputs in enumerate(model_inputs)
            ]

            outputs = self.compute(model, all_instances)

            if model.rank != 0:
                continue

            outputs = [[normalize_generation_text(output)] for output in outputs]

            # Save outputs
            save_args = Namespace(
                data_name=task,
                model_name="",
                engine="",
                repetition_penalty=0.0,
                temperature=0.0,
                top_p=0.0,
                max_tokens=self.max_new_tokens,
            )
            save_outputs(save_args, id_strs, outputs, chat_history, metadata, model_inputs, output_path)

        results["temp_dir_obj"] = temp_dir_obj
        return results

    def evaluate_responses(self, results: Dict[str, Any]) -> Dict[str, float]:
        """
        Evaluate responses for ZeroEval tasks.
        """
        temp_dir_obj = results["temp_dir_obj"]
        temp_dir = temp_dir_obj.name
        del results["temp_dir_obj"]

        eval_results = {}

        for task, filepath in results.items():
            try:
                # Special handling for zebra-grid task
                if task == "zebra-grid":
                    if self.zebra_solution_source == "public":
                        result, _ = zebra_grid_eval_model(
                            "%", filepath, solutions=self._zebra_public_solutions,
                            allow_empty_groups=True,
                            report_breakdown=self.zebra_report_breakdown,
                        )
                    elif self.zebra_report_breakdown or self.limit is not None or self.sample_ids is not None:
                        load_private_solutions()
                        result, _ = zebra_grid_eval_model(
                            "%", filepath, allow_empty_groups=True,
                            report_breakdown=self.zebra_report_breakdown,
                        )
                    else:
                        load_private_solutions()
                        result, _ = zebra_grid_eval_model("%", filepath)
                    eval_results[task] = float(result["Puzzle Acc"])
                    eval_results[f"{task}_cell_acc"] = float(result["Cell Acc"])
                    if self.zebra_report_breakdown:
                        for group, metrics in result["Breakdown"].items():
                            eval_results[f"{task}_{group}_acc"] = metrics["accuracy"]
                            eval_results[f"{task}_{group}_count"] = metrics["count"]
                else:
                    # Handle other tasks (numersense-v2, crux, math-l5)
                    eval_func = math_eval_model if task in ["numersense-v2", "math-l5"] else crux_eval_model
                    result, _ = eval_func("%", filepath)
                    eval_results[task] = float(result["Acc"])

                # Common metrics for all tasks
                eval_results[f"{task}_no_answer"] = float(result["No answer"])
                eval_results[f"{task}_reason_lens"] = float(result["Reason Lens"])

            except Exception as e:
                self.logger.error(f"Error evaluating responses for task {task}: {e}")
                raise e

        temp_dir_obj.cleanup()
        return eval_results

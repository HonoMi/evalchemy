import importlib.util
import inspect
import logging
import os
import random
import re
import sys
from abc import ABC, abstractmethod
from itertools import islice
from typing import Any, Callable, Dict, List, Optional, Type, Union

import lm_eval.models as lm_eval_models
import numpy as np
import torch
import torch.distributed as dist
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from transformers import PreTrainedTokenizerBase

from eval.answer_extraction import normalize_generation_text


logger = logging.getLogger(__name__)

PROMPT_THINK_TAG_SUFFIX = "Enclose your reasoning process within <think>...</think>. <think>"
TRAILING_ANSWER_CUE_RE = re.compile(
    r"\s*(?:#+\s*)?(?:(?:step-by-step|final)\s+)?answer\s*:\s*$",
    re.IGNORECASE,
)
PROMPT_BLOCK_START_RE = re.compile(r"(?m)^(?:Question|Problem|Prompt|問題):\s*$")


def strip_trailing_answer_cue(text: str) -> str:
    return TRAILING_ANSWER_CUE_RE.sub("", text).rstrip()


def extract_eval_prompt_metadata(prompt_text: str) -> Dict[str, Any]:
    block_starts = list(PROMPT_BLOCK_START_RE.finditer(prompt_text))
    block_count = len(block_starts)
    metadata: Dict[str, Any] = {
        "eval_prompt_block_count": block_count,
        "eval_fewshot_count": max(block_count - 1, 0),
    }
    if block_count > 1:
        metadata["eval_target_prompt"] = prompt_text[block_starts[-1].start() :].strip()
    return metadata


def _is_openai_completion_model(model: LM) -> bool:
    return (
        model.__class__.__name__
        in {
            "OpenAIChatCompletion",
            "OpenAICompletionsAPI",
            "LocalChatCompletion",
            "LocalCompletionsAPI",
        }
        or model.__class__.__module__.endswith("openai_completions")
    )


def _is_vllm_model(model: LM) -> bool:
    return (
        model.__class__.__name__ == "VLLM"
        or model.__class__.__module__.endswith("vllm_causallms")
    )


def truncate_prompt(
    text: str,
    tokenizer: PreTrainedTokenizerBase,
    max_model_len: int,
) -> str:
    budget = max_model_len - 10  # as sometimes results are a bit longer than the max_model_len
    if budget <= 0:
        raise NotImplementedError()

    # Some lm-eval harnesses return a str subclass carrying native token IDs.
    native_ids = getattr(text, "prompt_token_ids", None)
    tokens = native_ids if native_ids is not None else tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= budget:
        return text

    truncated_tokens = tokens[-budget:]
    if native_ids is not None:
        truncated_text = type(text)(tokenizer.decode(truncated_tokens, skip_special_tokens=False), truncated_tokens)
        truncated_length = len(truncated_tokens)
    else:
        truncated_text = tokenizer.decode(truncated_tokens, skip_special_tokens=True)
        truncated_length = len(tokenizer.encode(truncated_text, add_special_tokens=False))
    logger.warning(f'The prompt is truncated from {len(tokens)} to {truncated_length}'
                   f' due to the max token limit {max_model_len} ')
    return truncated_text



class BaseBenchmark(ABC):
    """Abstract base class for implementing LLM evaluation benchmarks."""

    def __init__(self, logger: Optional[logging.Logger] = None, system_instruction: Optional[str] = None):
        self.logger = logger or logging.getLogger(self.__class__.__name__)
        self.system_instruction = system_instruction
        self.extra_user_instruction = os.getenv("EVALCHEMY_EXTRA_USER_INSTRUCTION", "").strip()
        self._prompt_think_tag = bool(int(os.getenv("EVALCHEMY_PROMPT_THINK_TAG", 0)))
        self.shuffle_eval_samples = os.getenv("EVALCHEMY_SHUFFLE_EVAL_SAMPLES", "0") == "1"
        self.eval_sample_shuffle_seed = int(os.getenv("EVALCHEMY_EVAL_SAMPLE_SHUFFLE_SEED", "42"))
        self._logged_first_prompt = False


    def _normalize_model_args(self, model: LM, instances: List[Instance]) -> List[Instance]:
        is_openai_model = _is_openai_completion_model(model)
        is_vllm_model = _is_vllm_model(model)

        for instance in instances:
            seeds = None
            if "seed" in instance.args[1]:
                seeds = instance.args[1]["seed"]

                random.seed(seeds[0])
                np.random.seed(seeds[1])
                torch.manual_seed(seeds[2])

                if is_openai_model:
                    instance.args[1]["seed"] = seeds[0] if "seed" in instance.args[1] else None
                elif is_vllm_model or "UploadInstancesToHF" in model.__class__.__name__:
                    instance.args[1]["seed"] = seeds[0] if "seed" in instance.args[1] else None
                else:  # Huggingface does not support seed
                    _ = instance.args[1].pop("seed") if "seed" in instance.args[1] else None
            if "max_new_tokens" in instance.args[1]:
                max_new_tokens = instance.args[1].pop("max_new_tokens")
                if is_openai_model:
                    instance.args[1]["max_tokens"] = max_new_tokens
                    if "4o" in model.model:
                        instance.args[1]["max_tokens"] = min(max_new_tokens, 16384)
                elif is_vllm_model:
                    instance.args[1]["max_gen_toks"] = max_new_tokens
                else:  # Huggingface
                    instance.args[1]["max_new_tokens"] = max_new_tokens
        return instances

    def _prepare_messages(
        self, messages: List[Dict[str, str]], model: Optional[LM] = None
    ) -> Union[List[Dict[str, str]], str]:
        """Prepare messages with system instruction if available and apply chat template if model is provided.

        Args:
            messages: List of message dictionaries
            model: Optional language model instance for applying chat template

        Returns:
            If model is provided, returns the templated string. Otherwise returns the prepared message list.
        """
        if self.system_instruction:
            messages.insert(0, {"role": "system", "content": self.system_instruction})
        if self.extra_user_instruction:
            for message in messages:
                if message["role"] == "user":
                    message["content"] = (
                        strip_trailing_answer_cue(message["content"])
                        + " "
                        + self.extra_user_instruction
                    )
                    break

        if model is not None:
            tokenizer = model.tokenizer
            # Native tokenizers such as vLLM's MistralTokenizer implement chat
            # formatting without exposing a Hugging Face chat_template field.
            has_native_template = not hasattr(tokenizer, "chat_template") and callable(getattr(tokenizer, "apply_chat_template", None))
            if getattr(tokenizer, "chat_template", None) is not None or has_native_template:
                msg = model.apply_chat_template(messages)
            else:
                msg = ' '.join([m['content'] for m in messages])
            if self._prompt_think_tag:
                suffix = "\n" + PROMPT_THINK_TAG_SUFFIX
                native_ids = getattr(msg, "prompt_token_ids", None)
                if native_ids is not None:
                    # Keep the existing native prefix and only encode the new suffix.
                    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
                    msg = type(msg)(str(msg) + suffix, (*native_ids, *suffix_ids))
                else:
                    msg = msg.rstrip() + suffix
            return msg

        if self._prompt_think_tag:
            raise NotImplementedError()
        return messages

    def _log_first_prompt(self, prompts: List[Instance], model: LM) -> None:
        if self._logged_first_prompt or not prompts or getattr(model, "rank", 0) != 0:
            return

        prompt_text = prompts[0].args[0]
        task_name = self.__class__.__name__.replace("Benchmark", "")
        self.logger.info(
            "Task: %s; context prompt (starting on next line):\n%s",
            task_name,
            prompt_text,
        )
        self._logged_first_prompt = True

    def _record_prompts_on_docs(self, instances: List[Instance]) -> None:
        for instance in instances:
            prompt_text = instance.args[0]
            doc = getattr(instance, "doc", None)
            if isinstance(doc, dict):
                doc["eval_prompt"] = prompt_text
                doc["eval_prompt_full"] = prompt_text
                doc.update(extract_eval_prompt_metadata(prompt_text))

    def compute(self, model: LM, inputs: List[Instance], do_slice: bool = True) -> List[str]:
        inputs = self._normalize_model_args(model, inputs)
        self._record_prompts_on_docs(inputs)

        # Add task_name to each instance
        task_name = self.__class__.__name__.replace("Benchmark", "")
        for instance in inputs:
            instance.task_name = task_name

        if model.world_size > 1 and do_slice:
            prompts = list(islice(inputs, model.rank, len(inputs), model.world_size))
        else:
            prompts = inputs

        max_model_len = self._get_max_model_len(model)
        if max_model_len is not None:
            tokenizer = model.tokenizer
            truncated_prompts = []
            for prompt in prompts:
                prompt_text, gen_args = prompt.args
                # max_new_tokens = gen_args.get('max_gen_toks', gen_args.get('max_new_tokens', 2048))

                try:
                    truncated_prompt_text = truncate_prompt(
                        prompt_text,
                        tokenizer,
                        max_model_len,
                    )
                except Exception as e:
                    import pudb; pudb.set_trace()

                truncated_prompt = Instance(
                    prompt.request_type,
                    prompt.doc,
                    (truncated_prompt_text, gen_args),
                    prompt.idx,
                    prompt.metadata,
                    prompt.resps,
                    prompt.filtered_resps,
                    prompt.task_name,
                    prompt.doc_id,
                    prompt.repeats,
                )
                truncated_prompts.append(truncated_prompt)
            prompts = truncated_prompts

        self._log_first_prompt(prompts, model)
        results = model.generate_until(prompts)
        results = [normalize_generation_text(result) if result is not None else "" for result in results]
        if model.world_size > 1:
            all_results = [None for _ in range(model.world_size)]

            dist.all_gather_object(all_results, results)

            # Merge results from all ranks
            length = sum(len(res) for res in all_results if res is not None)
            merged = [None] * length
            for rank, sub_results in enumerate(all_results):
                if sub_results is not None:
                    for i, item in enumerate(sub_results):
                        merged[i * model.world_size + rank] = item
            return merged
        else:
            return results

    def _get_max_model_len(self, model) -> Optional[int]:
        if os.environ.get('EVALCHEMY_PROMPT_MAX_LEN', None) is not None:
            return int(os.environ.get('EVALCHEMY_PROMPT_MAX_LEN', None))
        elif hasattr(model.model.llm_engine, 'model_config')\
                and hasattr(model.model.llm_engine, 'model_config')\
                and hasattr(model.model.llm_engine.model_config, 'hf_config')\
                and hasattr(model.model.llm_engine.model_config.hf_config, 'max_position_embeddings'):
            return model.model.llm_engine.model_config.hf_config.max_position_embeddings
        else:
            return None

    @abstractmethod
    def generate_responses(self, model: LM) -> Dict[str, Any]:
        """Generate responses from the model for the benchmark tasks."""
        pass

    @abstractmethod
    def evaluate_responses(self, results: Dict[str, Any]) -> Dict[str, float]:
        """Evaluate the model's responses according to the benchmark's metrics."""
        pass

    def run_benchmark(self, model: LM) -> Dict[str, float]:
        """Run the complete benchmark evaluation pipeline."""
        print(f"Running {self.__class__.__name__} benchmark")
        generation_results = self.generate_responses(model)
        evaluation_results = self.evaluate_responses(generation_results)
        return evaluation_results


class TaskManager:
    """
    Enhanced task manager that dynamically loads and manages benchmarks.
    Provides a unified interface for both class-based benchmarks and legacy tasks.
    """

    def __init__(
        self,
        benchmarks_dir: str = "chat_benchmarks",
        task_list: Optional[List[str]] = None,
        task_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        **benchmark_kwargs,
    ):
        self.logger = logging.getLogger("TaskManager")
        self.tasks: Dict[str, Any] = {}
        self.benchmark_instances: Dict[str, BaseBenchmark] = {}
        self.benchmark_kwargs = benchmark_kwargs
        self.task_list = task_list
        self.task_configs = task_configs or {}
        self.list_of_tasks_that_require_annotator_model = []

        # Load benchmarks from directory
        self._load_benchmarks(benchmarks_dir)

    def _load_benchmarks(self, benchmarks_dir: str):
        """Dynamically load benchmarks from the specified directory."""
        current_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), benchmarks_dir)

        # Check if OpenAI API key is available
        has_openai_key = os.getenv("OPENAI_API_KEY") is not None
        if not has_openai_key:
            self.logger.warning("OPENAI_API_KEY not set. Tasks requiring OpenAI will be skipped.")

        # Temporarily set the API key to an empty string to prevent NoneType errors
        if not has_openai_key:
            os.environ["OPENAI_API_KEY"] = ""  # Empty string instead of None

        for item in os.listdir(current_dir):
            # Skip loading if task_list is provided and this item is not in it
            if self.task_list is not None and item not in self.task_list:
                continue

            item_path = os.path.join(current_dir, item)
            if not os.path.isdir(item_path) or item.startswith("__"):
                continue

            eval_path = os.path.join(item_path, "eval_instruct.py")
            if not os.path.exists(eval_path):
                self.logger.warning(f"eval_instruct.py not found in {item}")
                continue

            try:
                # Import the module
                sys.path.insert(0, item_path)
                spec = importlib.util.spec_from_file_location(f"eval.{benchmarks_dir}.{item}.eval_instruct", eval_path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                sys.path.pop(0)

                # Find benchmark class
                benchmark_classes = [
                    cls
                    for _, cls in inspect.getmembers(module, inspect.isclass)
                    if (
                        issubclass(cls, BaseBenchmark)
                        and cls != BaseBenchmark
                        and cls.__module__.replace(".", "/") in eval_path
                    )
                ]

                if not benchmark_classes:
                    self.logger.warning(f"No BaseBenchmark subclass found in {item}")
                    continue

                if len(benchmark_classes) > 1:
                    self.logger.warning(f"Multiple benchmark classes found in {item}, using first one")

                benchmark_class = benchmark_classes[0]

                # Check if this benchmark requires OpenAI as annotator model
                requires_annotator = "annotator_model" in inspect.signature(benchmark_class.__init__).parameters

                # Check if the benchmark explicitly requires OpenAI for annotation
                requires_openai = (
                    hasattr(benchmark_class, "REQUIRES_OPENAI_ANNOTATOR") and benchmark_class.REQUIRES_OPENAI_ANNOTATOR
                )

                if requires_annotator:
                    self.list_of_tasks_that_require_annotator_model.append(item)

                if not has_openai_key and requires_openai:
                    self.logger.warning(
                        f"Not loading {item} benchmark as it requires OpenAI as annotator model but OPENAI_API_KEY is not set"
                    )
                    continue

                self._register_benchmark(item, benchmark_class)

            except Exception as e:
                self.logger.error(f"Error loading benchmark from {item}: {str(e)}")
                continue

        # Clean up temporary environment variable if we set it
        if not has_openai_key and "OPENAI_API_KEY" in os.environ and os.environ["OPENAI_API_KEY"] == "":
            del os.environ["OPENAI_API_KEY"]

    def _register_benchmark(self, name: str, benchmark_class: Type[BaseBenchmark]):
        """Register a benchmark class and create its instance."""
        try:
            init_params = inspect.signature(benchmark_class.__init__).parameters
            valid_kwargs = {}
            merged_kwargs = dict(self.benchmark_kwargs)
            merged_kwargs.update(self.task_configs.get(name, {}))

            # Only pass kwargs that the benchmark's __init__ accepts
            # Filter out None values to let benchmarks use their default values
            for param_name, param in init_params.items():
                if param_name in merged_kwargs:
                    value = merged_kwargs[param_name]
                    # Only pass the argument if it's not None, so benchmarks can use defaults
                    if value is not None:
                        valid_kwargs[param_name] = value
                        self.logger.debug(f"Passing {param_name}={value} to {name} benchmark")

            # Ensure system_instruction is passed if available and not None
            if (
                "system_instruction" in merged_kwargs
                and merged_kwargs["system_instruction"] is not None
            ):
                valid_kwargs["system_instruction"] = merged_kwargs["system_instruction"]

            instance = benchmark_class(**valid_kwargs)

            self.tasks[name] = benchmark_class
            self.benchmark_instances[name] = instance

            self.logger.debug(f"Successfully registered benchmark: {name}")

        except Exception as e:
            self.logger.error(f"Error registering benchmark {name}: {str(e)}")

    def get_list_generate_responses(self, task_list: List[str]) -> List[Callable]:
        """Get list of generate_responses methods for given tasks."""
        methods = []
        for task in task_list:
            if task in self.benchmark_instances:
                methods.append(self.benchmark_instances[task].generate_responses)
            else:
                self.logger.warning(f"Task not found: {task}")
        return methods

    def get_list_evaluates(self, task_list: List[str]) -> List[Callable]:
        """Get list of evaluate_responses methods for given tasks."""
        methods = []
        for task in task_list:
            if task in self.benchmark_instances:
                methods.append(self.benchmark_instances[task].evaluate_responses)
            else:
                self.logger.warning(f"Task not found: {task}")
        return methods

    @property
    def available_tasks(self) -> List[str]:
        """Get list of all available tasks."""
        return list(self.tasks.keys())

    def get_benchmark(self, name: str) -> Optional[BaseBenchmark]:
        """Get a benchmark instance by name."""
        return self.benchmark_instances.get(name)

    def is_valid_task(self, task_name: str) -> bool:
        """Check if a task name is valid."""
        return task_name in self.tasks

    def requires_annotator_model(self, task_name: str) -> bool:
        """
        Check if a task requires an annotator model by inspecting its __init__ signature.

        Args:
            task_name: The name of the task to check

        Returns:
            bool: True if the task's __init__ has an annotator_model parameter, False otherwise
        """
        if task_name in self.list_of_tasks_that_require_annotator_model:
            return True
        if task_name not in self.tasks:
            self.logger.warning(f"Task not found: {task_name}")
            return False

        task_cls = self.tasks[task_name]

        # Get the signature of the task's __init__ method
        init_params = inspect.signature(task_cls.__init__).parameters

        # Check if 'annotator_model' is in the parameters
        return "annotator_model" in init_params


def evaluate(
    lm: LM, task_manager: TaskManager, task_list: List[str], verbosity: str = "INFO", **eval_kwargs
) -> Dict[str, Dict]:
    """
    Evaluate the language model on the given tasks.

    Args:
        lm: The language model to evaluate
        task_manager: Task manager containing the benchmarks
        task_list: List of task names to evaluate
        verbosity: Logging verbosity level
        **eval_kwargs: Additional kwargs for evaluation

    Returns:
        Dictionary containing evaluation results for each task
    """
    logger = logging.getLogger("evaluate")
    logger.setLevel(getattr(logging, verbosity))

    results = {"results": {}}

    # Validate tasks
    valid_tasks = [t for t in task_list if task_manager.is_valid_task(t)]
    if len(valid_tasks) != len(task_list):
        invalid_tasks = set(task_list) - set(valid_tasks)
        logger.warning(f"Skipping invalid tasks: {invalid_tasks}")

    if not valid_tasks:
        logger.error("No valid tasks to evaluate")
        return results

    # Run evaluations
    for task_name in valid_tasks:
        try:
            benchmark = task_manager.get_benchmark(task_name)
            if benchmark:
                logger.info(f"Evaluating {task_name}")
                results["results"][task_name] = benchmark.run_benchmark(lm)
        except Exception as e:
            logger.error(f"Error evaluating {task_name}: {str(e)}")
            results["results"][task_name] = {"error": str(e)}

    return results


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    # Initialize task manager
    task_manager = TaskManager()

    # Print available tasks
    print("Available tasks:", task_manager.available_tasks)

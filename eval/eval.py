import argparse
import concurrent.futures
import functools
import inspect
import json
import logging
import os
import sys
import time
import math
import threading
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

from packaging.version import InvalidVersion, Version
import transformers
from transformers.utils.import_utils import _LazyModule


def ensure_transformers_multimodal_auto_model_compat() -> None:
    if not getattr(_LazyModule, "_evalchemy_multimodal_auto_model_compat_patched", False):
        original_getattr = _LazyModule.__getattr__

        def compat_getattr(self, name):
            if name == "AutoModelForVision2Seq":
                try:
                    return original_getattr(self, name)
                except AttributeError:
                    alias = original_getattr(self, "AutoModelForImageTextToText")
                    setattr(self, name, alias)
                    return alias
            if name == "AutoModelForImageTextToText":
                try:
                    return original_getattr(self, name)
                except AttributeError:
                    alias = original_getattr(self, "AutoModelForVision2Seq")
                    setattr(self, name, alias)
                    return alias
            return original_getattr(self, name)

        _LazyModule.__getattr__ = compat_getattr
        _LazyModule._evalchemy_multimodal_auto_model_compat_patched = True

    vision2seq_cls = getattr(transformers, "AutoModelForVision2Seq", None)
    image_text_to_text_cls = getattr(transformers, "AutoModelForImageTextToText", None)

    if vision2seq_cls is None and image_text_to_text_cls is not None:
        transformers.AutoModelForVision2Seq = image_text_to_text_cls
    if image_text_to_text_cls is None and vision2seq_cls is not None:
        transformers.AutoModelForImageTextToText = vision2seq_cls


ensure_transformers_multimodal_auto_model_compat()

import lm_eval.api.metrics
import lm_eval.api.registry
import lm_eval.api.task
import lm_eval.models
import torch.distributed as dist
import yaml
from lm_eval import evaluator as pretrain_evaluator
from lm_eval import utils
from lm_eval.api.model import LM
from lm_eval.loggers import EvaluationTracker, WandbLogger
from lm_eval.loggers.utils import add_env_info, add_tokenizer_info, get_git_commit_hash
from lm_eval.tasks import TaskManager as PretrainTaskManager
from lm_eval.utils import sanitize_model_name, simple_parse_args_string
from lm_eval.utils import handle_non_serializable as _orig_handle

from eval.chat_benchmarks.curator_lm import CuratorAPIModel  # register curator model
from eval.chat_benchmarks.precomputed_hf_lm import PrecomputedHFLM  # register precomputed_hf model
from eval.chat_benchmarks.upload_to_hf_lm import UploadInstancesToHF  # register upload_to_hf model
from eval.constants import LIST_OPENAI_MODELS
from eval.eval_tracker import DCEvaluationTracker
from eval.task import TaskManager as InstructTaskManager

from chat_template_lib import get_hf_chat_template, patch_hf_apply_chat_template


_BIT_CAP = 15_000
logger = logging.getLogger(__name__)


from lm_eval.api.instance import Instance

_SAMPLING_INFO_ONCE = False


def start_progress_heartbeat(
    operation_name: str,
    interval_seconds: float = 30.0,
):
    start_time = time.time()
    stop_event = threading.Event()

    def _heartbeat():
        while not stop_event.wait(interval_seconds):
            elapsed = time.time() - start_time
            logger.info("%s still running... elapsed=%.1fs", operation_name, elapsed)

    thread = threading.Thread(
        target=_heartbeat,
        name=f"heartbeat:{operation_name}",
        daemon=True,
    )
    thread.start()
    return stop_event, start_time, thread


try:
    from lm_eval.__main__ import parse_eval_args as _lm_eval_parse_eval_args
    from lm_eval.__main__ import setup_parser as _lm_eval_setup_parser
except ImportError:
    _lm_eval_parse_eval_args = None
    _lm_eval_setup_parser = None


def setup_lm_eval_parser():
    if _lm_eval_setup_parser is not None:
        return _lm_eval_setup_parser()

    from lm_eval._cli.harness import HarnessCLI

    cli = HarnessCLI()
    parser = cli._subparsers.choices.get("run")
    if parser is None:
        raise RuntimeError("Failed to locate lm-eval 'run' parser for compatibility mode.")
    parser._evalchemy_harness_cli = cli
    return parser


def parse_lm_eval_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    if _lm_eval_parse_eval_args is not None:
        return _lm_eval_parse_eval_args(parser)

    cli = getattr(parser, "_evalchemy_harness_cli", None)
    if cli is not None:
        return cli.parse_args()
    return parser.parse_args()


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def _is_chat_template_kwarg_error(exc: Exception, kwarg: str) -> bool:
    message = str(exc)
    return kwarg in message and (
        "unexpected keyword argument" in message
        or "got an unexpected keyword argument" in message
        or "takes no keyword argument" in message
        or "takes no argument" in message
        or "macro" in message
    )


def _patch_apply_chat_template_for_reasoning_kwargs(
    *,
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
) -> None:
    defaults = {}
    if enable_thinking is not None:
        defaults["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        defaults["reasoning_effort"] = reasoning_effort
    if not defaults:
        return

    import transformers

    for class_name in ("PreTrainedTokenizerBase", "ProcessorMixin"):
        try:
            cls = getattr(transformers, class_name, None)
        except Exception as exc:
            logger.debug("Skipping %s reasoning kwargs patch: %r", class_name, exc)
            continue
        if cls is None or not hasattr(cls, "apply_chat_template"):
            continue

        if not getattr(cls, "_evalchemy_reasoning_kwargs_patch_installed", False):
            original = cls.apply_chat_template

            @functools.wraps(original)
            def wrapped_apply_chat_template(
                self,
                *args,
                __original=original,
                **kwargs,
            ):
                patched_kwargs = dict(kwargs)
                default_reasoning_kwargs = getattr(
                    type(self),
                    "_evalchemy_default_reasoning_kwargs",
                    {},
                )
                for key, value in default_reasoning_kwargs.items():
                    if value is not None and key not in patched_kwargs:
                        patched_kwargs[key] = value

                while True:
                    try:
                        return __original(self, *args, **patched_kwargs)
                    except Exception as exc:
                        removed_unsupported_kwarg = False
                        for key in default_reasoning_kwargs:
                            if (
                                key in patched_kwargs
                                and _is_chat_template_kwarg_error(exc, key)
                            ):
                                patched_kwargs.pop(key, None)
                                removed_unsupported_kwarg = True
                        if not removed_unsupported_kwarg:
                            raise

            cls.apply_chat_template = wrapped_apply_chat_template
            cls._evalchemy_reasoning_kwargs_patch_installed = True

        cls._evalchemy_default_reasoning_kwargs = {
            **getattr(cls, "_evalchemy_default_reasoning_kwargs", {}),
            **defaults,
        }


def patch_apply_chat_template_for_enable_thinking(enable_thinking: Optional[bool]) -> None:
    _patch_apply_chat_template_for_reasoning_kwargs(enable_thinking=enable_thinking)


def patch_apply_chat_template_for_reasoning_effort(reasoning_effort: Optional[str]) -> None:
    _patch_apply_chat_template_for_reasoning_kwargs(reasoning_effort=reasoning_effort)


def _normalize_model_name(model_name: Any) -> Optional[str]:
    if not isinstance(model_name, str):
        return None
    normalized = model_name.strip().strip('"').strip("'")
    return normalized or None


def _extract_model_name_from_model_args(
    model_args: Union[str, Dict[str, Any], None],
) -> Optional[str]:
    if isinstance(model_args, dict):
        args_dict = model_args
    elif isinstance(model_args, str) and model_args:
        args_dict = simple_parse_args_string(model_args)
    else:
        args_dict = {}

    for key in ("pretrained", "model", "model_name"):
        model_name = _normalize_model_name(args_dict.get(key))
        if model_name is not None:
            return model_name
    return None


def _is_probable_hf_repo_id(model_name: Any) -> bool:
    normalized = _normalize_model_name(model_name)
    if normalized is None:
        return False
    if os.path.exists(normalized):
        return False
    if normalized.startswith(("/", "./", "../")):
        return False
    return normalized.count("/") == 1


def _collect_hf_snapshot_status(snapshot_path: Union[str, Path]) -> Dict[str, Any]:
    path = Path(snapshot_path)
    status = {
        "snapshot_path": str(path),
        "index_exists": False,
        "required_shards": [],
        "present_shards": [],
        "missing_shards": [],
        "incomplete_files": [],
        "present_size_bytes": 0,
    }

    if not path.exists():
        return status

    for file_path in path.iterdir():
        if file_path.exists() and file_path.is_file():
            status["present_size_bytes"] += file_path.stat().st_size

    hub_root = path.parents[1] if len(path.parents) >= 2 else path.parent
    incomplete_files = sorted(str(p) for p in hub_root.rglob("*.incomplete"))
    status["incomplete_files"] = incomplete_files

    index_path = path / "model.safetensors.index.json"
    if not index_path.exists():
        return status

    status["index_exists"] = True
    try:
        index_data = json.loads(index_path.read_text())
    except Exception:
        return status

    required_shards = sorted(set(index_data.get("weight_map", {}).values()))
    present_shards = [shard for shard in required_shards if (path / shard).exists()]
    missing_shards = [shard for shard in required_shards if not (path / shard).exists()]

    status["required_shards"] = required_shards
    status["present_shards"] = present_shards
    status["missing_shards"] = missing_shards
    return status


def ensure_local_hf_snapshot(
    model_type: Union[str, LM],
    model_args: Union[str, Dict[str, Any], None],
) -> Union[str, Dict[str, Any], None]:
    if not isinstance(model_type, str):
        return model_args

    model_name = _extract_model_name_from_model_args(model_args)
    if not _is_probable_hf_repo_id(model_name):
        return model_args

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        logger.warning("huggingface_hub is unavailable; skipping snapshot preflight for %s: %r", model_name, exc)
        return model_args

    parsed_args = dict(model_args) if isinstance(model_args, dict) else simple_parse_args_string(model_args or "")

    local_snapshot = None
    try:
        local_snapshot = snapshot_download(repo_id=model_name, local_files_only=True)
    except Exception:
        local_snapshot = None

    if local_snapshot is not None:
        status = _collect_hf_snapshot_status(local_snapshot)
        required = len(status["required_shards"])
        present = len(status["present_shards"])
        missing = status["missing_shards"]
        incomplete = status["incomplete_files"]
        logger.info(
            "HF snapshot preflight for %s: local_snapshot=%s, shards_present=%d/%d, incomplete_files=%d",
            model_name,
            local_snapshot,
            present,
            required,
            len(incomplete),
        )
        if missing:
            logger.warning("HF snapshot for %s is missing shards: %s", model_name, missing)
        if incomplete:
            logger.warning("HF snapshot for %s has incomplete files: %s", model_name, incomplete)
    else:
        logger.info("HF snapshot preflight for %s: no local snapshot found; starting download.", model_name)

    heartbeat_stop, heartbeat_start, heartbeat_thread = start_progress_heartbeat(
        f"Hugging Face snapshot preparation for {model_name}",
    )
    try:
        snapshot_path = snapshot_download(repo_id=model_name)
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=1.0)

    status = _collect_hf_snapshot_status(snapshot_path)
    if status["missing_shards"] or status["incomplete_files"]:
        raise RuntimeError(
            f"Hugging Face snapshot for {model_name} is still incomplete after download. "
            f"missing_shards={status['missing_shards']} incomplete_files={status['incomplete_files']}"
        )

    logger.info(
        "HF snapshot ready for %s: path=%s, shards=%d, size=%.2f GiB, elapsed=%.1fs",
        model_name,
        snapshot_path,
        len(status["present_shards"]),
        status["present_size_bytes"] / (1024 ** 3),
        time.time() - heartbeat_start,
    )

    for key in ("pretrained", "model", "model_name"):
        if _normalize_model_name(parsed_args.get(key)) == model_name:
            parsed_args[key] = snapshot_path
    tokenizer_name = _normalize_model_name(parsed_args.get("tokenizer"))
    if tokenizer_name in {None, model_name}:
        parsed_args["tokenizer"] = snapshot_path

    return parsed_args


def _is_gemma4_model_name(model_name: Any) -> bool:
    normalized = _normalize_model_name(model_name)
    if normalized is None:
        return False
    lowered = normalized.lower().replace("_", "-")
    return "gemma-4" in lowered or "gemma4" in lowered


def _parse_version_or_none(version_string: str) -> Optional[Version]:
    try:
        return Version(version_string)
    except InvalidVersion:
        return None


def ensure_vllm_model_compatibility(
    model_type: Union[str, LM],
    model_args: Union[str, Dict[str, Any], None],
) -> None:
    if not isinstance(model_type, str) or model_type != "vllm":
        return

    model_name = _extract_model_name_from_model_args(model_args)
    if not _is_gemma4_model_name(model_name):
        return

    try:
        import vllm
    except Exception:
        return

    min_vllm = Version("0.19.0")
    min_transformers = Version("5.5.0")
    vllm_version_raw = getattr(vllm, "__version__", "unknown")
    transformers_version_raw = getattr(transformers, "__version__", "unknown")
    vllm_version = _parse_version_or_none(vllm_version_raw)
    transformers_version = _parse_version_or_none(transformers_version_raw)

    problems = []
    if vllm_version is None or vllm_version < min_vllm:
        problems.append(f"vllm>={min_vllm} is required (found {vllm_version_raw})")
    if transformers_version is None or transformers_version < min_transformers:
        problems.append(
            f"transformers>={min_transformers} is required (found {transformers_version_raw})"
        )

    if problems:
        raise ValueError(
            "Gemma 4 is not compatible with the current vLLM stack. "
            f"model={model_name}, vllm={vllm_version_raw}, transformers={transformers_version_raw}. "
            "Gemma 4 support was added in vLLM v0.19.0, and older versions fail while parsing the "
            "Gemma 4 rope_scaling configuration. "
            + "; ".join(problems)
        )


def update_model_args_with_key(model_args: Union[str, Dict[str, Any], None], key: str, value):
    if isinstance(model_args, dict):
        updated = dict(model_args)
        updated[key] = value
        return updated

    serialized_value = "True" if value is True else "False" if value is False else str(value)
    if not model_args:
        return f"{key}={serialized_value}"

    args_list = [arg for arg in model_args.split(",") if arg and not arg.startswith(f"{key}=")]
    args_list.append(f"{key}={serialized_value}")
    return ",".join(args_list)


def normalize_eval_args(args: argparse.Namespace) -> argparse.Namespace:
    defaults = {
        "apply_chat_template": False,
        "batch_size": 1,
        "check_integrity": False,
        "confirm_run_unsafe_code": False,
        "enable_thinking": None,
        "fewshot_as_multiturn": False,
        "gen_kwargs": None,
        "hf_hub_log_args": None,
        "limit": None,
        "log_samples": False,
        "max_batch_size": None,
        "metadata": None,
        "predict_only": False,
        "reasoning_effort": None,
        "samples": None,
        "shuffle_eval_samples": False,
        "eval_sample_shuffle_seed": 42,
        "seed": [0, 1234, 1234, 1234],
        "show_config": False,
        "trust_remote_code": False,
        "use_cache": None,
        "verbosity": None,
        "wandb_args": None,
        "wandb_config_args": None,
        "write_out": False,
    }
    for key, value in defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)

    if isinstance(args.tasks, list):
        args.tasks = ",".join(args.tasks)

    if isinstance(args.hf_hub_log_args, str):
        args.hf_hub_log_args = simple_parse_args_string(args.hf_hub_log_args)
    elif args.hf_hub_log_args is None:
        args.hf_hub_log_args = {}
    else:
        args.hf_hub_log_args = dict(args.hf_hub_log_args)

    return args


def parse_mapping_arg(value: Optional[Union[str, Dict[str, Any]]]) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    return simple_parse_args_string(value)


def add_argument_if_missing(container, *name_or_flags, **kwargs):
    option_string_actions = getattr(container, "_option_string_actions", None)
    if option_string_actions is None and hasattr(container, "_container"):
        option_string_actions = getattr(container._container, "_option_string_actions", {})

    option_strings = [flag for flag in name_or_flags if isinstance(flag, str) and flag.startswith("-")]
    if option_string_actions is not None and any(flag in option_string_actions for flag in option_strings):
        return None

    return container.add_argument(*name_or_flags, **kwargs)

def _instance_post_init_(self) -> None:
    global _SAMPLING_INFO_ONCE
    is_sampling_params_injected = False

    for key, value in os.environ.items():

        if key.startswith('EVALCHEMY_SAMPLING_'):
            is_sampling_params_injected = True
            genkey = key[len('EVALCHEMY_SAMPLING_'):].lower()
            try:
                val = json.loads(value)
            except Exception:
                val = value
            if isinstance(self.arguments[1], dict):
                self.arguments[1][genkey] = val
                if not _SAMPLING_INFO_ONCE:
                    logger.info(f"Setting Instance.gen_kwargs['{genkey}'] from environment variable {key}: {val}")
            else:
                if not _SAMPLING_INFO_ONCE:
                    logger.info(f"Cannot set Instance.gen_kwargs['{genkey}'] because arguments[1] is not a dict")

    if is_sampling_params_injected:
        _SAMPLING_INFO_ONCE = True


Instance.__post_init__ = _instance_post_init_


def handle_non_serializable_extended(o):
    """
    Delegates to the stock helper, but for gigantic SymPy Integer /
    Rational objects returns a short placeholder *without* calling str().
    """
    try:
        from sympy import Integer, Rational

        if isinstance(o, Integer):
            if o.p.bit_length() > _BIT_CAP:
                digits = int(o.p.bit_length() * math.log10(2)) + 1
                return f"<Integer ~{digits} digits>"
            return str(int(o))  # safe: fits under the guard

        if isinstance(o, Rational):
            num_bits = o.p.bit_length()
            den_bits = o.q.bit_length()
            if num_bits > _BIT_CAP or den_bits > _BIT_CAP:
                d_num = int(num_bits * math.log10(2)) + 1
                d_den = int(den_bits * math.log10(2)) + 1
                return f"<Rational {d_num}/{d_den} digits>"
            return str(o)  # small enough
    except ModuleNotFoundError:
        pass

    # Everything else: NumPy ints, sets, etc.
    return _orig_handle(o)


def setup_custom_parser():
    """
    Create a custom argument parser that extends lm-eval-harness parser.
    """
    parser = setup_lm_eval_parser()
    db_group = parser.add_argument_group("database")

    add_argument_if_missing(
        db_group, "--model_id", type=str, default=None, help="Model UUID for direct database tracking"
    )

    add_argument_if_missing(
        parser, "--use_database", action="store_true", help="Where to use PostgreSQL Database to track results."
    )
    add_argument_if_missing(
        parser,
        "--model_name",
        type=str,
        default=None,
        help="Model name for direct database tracking. If not set, the model path will be used instead.",
    )
    add_argument_if_missing(
        db_group,
        "--overwrite-database",
        action="store_true",
        help="By default, we do not overwrite database entry, but if this is passed, we will compute eval even if found in database.",
    )

    add_argument_if_missing(
        db_group,
        "--is_external_model",
        action="store_true",
        help="By default, the model is stored as internal in the database. If set, this is overwritten to external.",
    )

    add_argument_if_missing(
        parser,
        "--creation_location",
        type=str,
        default="NA",
        help="Specifies which compute server is used for evaluating the model.",
    )

    add_argument_if_missing(
        parser,
        "--created_by",
        type=str,
        default="NA",
        help="Specifies who evaluates the model.",
    )

    add_argument_if_missing(
        parser,
        "--annotator_model",
        type=str,
        default="auto",
        help="Judge model used to evaluate generations. Example: gpt-4o-mini-2024-07-18",
    )
    add_argument_if_missing(
        parser,
        "--max_tokens",
        type=str,
        default=None,
        help="Maximum length of model generatd tokens.",
    )

    add_argument_if_missing(
        parser,
        "--config",
        type=str,
        help="Path to config yaml. Overwrites --batch_size, --tasks, --annotator_model, and --max_tokens",
    )
    add_argument_if_missing(
        parser,
        "--df_mcq_data_file",
        type=str,
        default=None,
        help="Path to the JSON file used by the DF_MCQ task.",
    )
    add_argument_if_missing(
        parser,
        "--debug",
        action="store_true",
        help="Run evalutaions in debug mode on a few examples",
    )
    add_argument_if_missing(
        parser,
        "--custom_chat_template_name",
        type=str,
        default=None,
    )
    add_argument_if_missing(
        parser,
        "--enable_thinking",
        nargs="?",
        const=True,
        default=None,
        type=str_to_bool,
        help=(
            "Pass `enable_thinking` to the tokenizer chat template when supported. "
            "Use `--enable_thinking false` to disable it explicitly."
        ),
    )
    add_argument_if_missing(
        parser,
        "--reasoning_effort",
        type=str,
        choices=("low", "medium", "high"),
        default=None,
        help="Pass `reasoning_effort` to the tokenizer chat template when supported.",
    )
    add_argument_if_missing(
        parser,
        "--shuffle_eval_samples",
        nargs="?",
        const=True,
        default=False,
        type=str_to_bool,
        help="Shuffle evaluation samples before applying --limit.",
    )
    add_argument_if_missing(
        parser,
        "--eval_sample_shuffle_seed",
        type=int,
        default=42,
        help="Seed used by --shuffle_eval_samples.",
    )

    return parser


def evaluate(
    lm: LM,
    task_manager: InstructTaskManager,
    pretrain_task_manager: PretrainTaskManager,
    task_list: List[str],
    batch_sizes_list: List[int],
    verbosity: str = "INFO",
    args=None,
    **eval_kwargs,
) -> Dict[str, Dict]:
    """
    Evaluate the language model on the given tasks.

    Args:
        lm (LM):
            Language model instance to evaluate.
        task_manager (InstructTaskManager):
            Manager for instruction-based evaluation tasks.
        pretrain_task_manager (PretrainTaskManager):
            Manager for pre-training evaluation tasks.
        task_list (List[str]):
            List of task names to evaluate the model on.
        batch_sizes_list (List[int]):
            List of batch sizes for each task.
        verbosity (str, optional):
            Logging verbosity level. Defaults to "INFO".
        args (Any, optional):
            Additional arguments to pass to the evaluation. Defaults to None.
        **eval_kwargs:
            Additional keyword arguments for evaluation configuration.

    Returns:
        Dict[str, Dict]:
            Dictionary mapping task names to their evaluation results.
            Each result dictionary contains metrics specific to that task.
    """
    eval_logger = logger
    eval_logger.setLevel(getattr(logging, f"{verbosity}"))

    # Split tasks between benchmark and pretrain
    benchmark_tasks = [t for t in task_list if t in task_manager.tasks]
    benchmark_batch_sizes = [b for (t, b) in zip(task_list, batch_sizes_list) if t in task_manager.tasks]
    pretrain_tasks = [t for t in task_list if t in pretrain_task_manager.all_tasks]
    pretrain_batch_sizes = [b for (t, b) in zip(task_list, batch_sizes_list) if t in pretrain_task_manager.all_tasks]

    unknown_tasks = set(task_list).difference(set(benchmark_tasks)).difference(set(pretrain_tasks))

    if len(unknown_tasks) > 0:
        raise ValueError(f"Tasks {unknown_tasks} are not recognized.")

    if benchmark_tasks:
        eval_logger.info(f"Benchmark tasks to evaluate: {benchmark_tasks}")
    if pretrain_tasks:
        eval_logger.info(f"Pretrain tasks to evaluate: {pretrain_tasks}")

    results = {"results": {}}

    # Run benchmark evaluations - sequential generation, parallel evaluation
    if benchmark_tasks:
        # Sequential generation since it's GPU-bound
        generate_methods = task_manager.get_list_generate_responses(benchmark_tasks)
        generation_results = []
        valid_tasks = []  # Keep track of valid tasks
        for method, task, batch_size in zip(generate_methods, benchmark_tasks, benchmark_batch_sizes):
            if args.model == "hf":
                lm.batch_size_per_gpu = batch_size
            elif args.model == "vllm":
                lm.batch_size = batch_size
            result = method(lm)
            if result is not None:  # Only keep valid results and their corresponding tasks
                generation_results.append(result)
                valid_tasks.append(task)
        # Get evaluation methods only for valid tasks

        if lm is not None and not hasattr(lm, "upload_to_hub"):
            evaluate_methods = task_manager.get_list_evaluates(valid_tasks)
            cpu_count = os.cpu_count()

            max_workers = min(len(valid_tasks), cpu_count * 2)
            if lm.world_size <= 1 or lm.rank == 0:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    evaluate_results = list(
                        executor.map(
                            lambda func_args: func_args[0](func_args[1]), zip(evaluate_methods, generation_results)
                        )
                    )

                # Store results using valid tasks for correct mapping
                for task, result in zip(valid_tasks, evaluate_results):
                    results["results"][task] = result

    # Run pretrain evaluations if any exist
    if pretrain_tasks and args is not None:
        try:
            for pretrain_task, batch_size in zip(pretrain_tasks, pretrain_batch_sizes):
                pretrain_eval_kwargs = {
                    "model": args.model,
                    "model_args": args.model_args,
                    "tasks": [pretrain_task],
                    "num_fewshot": args.num_fewshot,
                    "batch_size": batch_size,
                    "max_batch_size": args.max_batch_size,
                    "device": args.device,
                    "use_cache": args.use_cache,
                    "limit": args.limit,
                    "check_integrity": args.check_integrity,
                    "write_out": args.write_out,
                    "log_samples": args.log_samples,
                    "evaluation_tracker": args.evaluation_tracker if hasattr(args, "evaluation_tracker") else None,
                    "system_instruction": args.system_instruction,
                    "apply_chat_template": args.apply_chat_template,
                    "fewshot_as_multiturn": args.fewshot_as_multiturn,
                    "gen_kwargs": args.gen_kwargs,
                    "task_manager": pretrain_task_manager,
                    "verbosity": args.verbosity,
                    "predict_only": args.predict_only,
                    "random_seed": args.seed[0] if hasattr(args, "seed") else None,
                    "numpy_random_seed": args.seed[1] if hasattr(args, "seed") else None,
                    "torch_random_seed": args.seed[2] if hasattr(args, "seed") else None,
                    "fewshot_random_seed": args.seed[3] if hasattr(args, "seed") else None,
                }
                if "shuffle_eval_samples" in inspect.signature(pretrain_evaluator.simple_evaluate).parameters:
                    pretrain_eval_kwargs["shuffle_eval_samples"] = args.shuffle_eval_samples
                    pretrain_eval_kwargs["eval_sample_shuffle_seed"] = args.eval_sample_shuffle_seed
                pretrain_results = pretrain_evaluator.simple_evaluate(**pretrain_eval_kwargs)
                if pretrain_results is not None:
                    results["results"].update(pretrain_results.get("results", {}))
        except Exception as e:
            eval_logger.error(f"Error in pretrain evaluation: {str(e)}")

    # If we're using UploadInstancesToHF, make sure to call upload_to_hub
    if lm is not None and hasattr(lm, "upload_to_hub") and callable(lm.upload_to_hub):
        try:
            eval_logger.info("Uploading accumulated instances to HuggingFace Hub...")
            lm.upload_to_hub()
        except Exception as e:
            eval_logger.error(f"Error uploading instances to HF: {str(e)}")
            import traceback

            traceback.print_exc()

    # If we're using PrecomputedHFLM, update the README with evaluation results
    if lm is not None and hasattr(lm, "update_repo_readme") and callable(lm.update_repo_readme):
        try:
            eval_logger.info("Updating repository README with evaluation results...")
            if isinstance(args.model_args, dict):
                repo_id = args.model_args.get("repo_id", "")
            else:
                repo_id = args.model_args.strip("repo_id=")
            local_readme_path = os.path.join(
                args.output_path, repo_id.replace("/", "__") + "_README.md"
            )
            lm.update_repo_readme(results, local_readme_path=local_readme_path)
        except Exception as e:
            eval_logger.error(f"Error updating repository README: {str(e)}")
            import traceback

            traceback.print_exc()

    return results


def update_model_args_with_name(
    model_args: Union[str, Dict[str, Any], None],
    model_name: str,
):
    """
    Update model_args string to include pretrained model name if not already present.

    Args:
        model_args: Original model args string
        model_name: Model name to add

    Returns:
        str: Updated model args string
    """
    if isinstance(model_args, dict):
        updated = dict(model_args)
        if "pretrained" not in updated:
            updated["pretrained"] = model_name
        else:
            assert (
                updated["pretrained"] == model_name
            ), f"Provided model_args contains different pretrained model '{updated['pretrained']}' than specified model_name '{model_name}'"
        return updated

    if not model_args:
        return f"pretrained={model_name}"

    args_dict = simple_parse_args_string(model_args)
    if "pretrained" not in args_dict:
        return f"pretrained={model_name},{model_args}"
    else:
        assert (
            args_dict["pretrained"] == model_name
        ), f"Provided model_args contains different pretrained model '{args_dict['pretrained']}' than specified model_name '{model_name}'"
    return model_args


def cli_evaluate(args: Optional[argparse.Namespace] = None) -> None:
    """
    Command-line interface for evaluating language models.

    Args:
        args: Command line arguments. If None, will parse from sys.argv
    """
    # Parse arguments if not provided
    if not args:
        parser = setup_custom_parser()
        args = parse_lm_eval_args(parser)
    args = normalize_eval_args(args)
    args.verbosity = args.verbosity or "INFO"
    os.environ["EVALCHEMY_SHUFFLE_EVAL_SAMPLES"] = "1" if args.shuffle_eval_samples else "0"
    os.environ["EVALCHEMY_EVAL_SAMPLE_SHUFFLE_SEED"] = str(args.eval_sample_shuffle_seed)

    if args.enable_thinking is not None:
        patch_apply_chat_template_for_enable_thinking(args.enable_thinking)
        logger.info("Applying enable_thinking=%s via tokenizer chat template patch", args.enable_thinking)

    if args.reasoning_effort is not None:
        patch_apply_chat_template_for_reasoning_effort(args.reasoning_effort)
        logger.info("Applying reasoning_effort=%s via tokenizer chat template patch", args.reasoning_effort)

    if args.custom_chat_template_name is not None:
        patch_hf_apply_chat_template(get_hf_chat_template(args.custom_chat_template_name))

    import socket
    logger.info('hostname: %s', socket.gethostname())

    task_configs = {}
    if args.config is not None:
        # This overwrites `--tasks` and `--batch_size`
        with open(args.config, "r") as file:
            tasks_yaml = yaml.safe_load(file)
        args.tasks = ",".join([t["task_name"] for t in tasks_yaml["tasks"]])
        batch_sizes_list = [int(t["batch_size"]) if t["batch_size"] != "auto" else "auto" for t in tasks_yaml["tasks"]]
        task_configs = {
            task["task_name"]: {key: value for key, value in task.items() if key not in {"task_name", "batch_size"}}
            for task in tasks_yaml["tasks"]
            if any(key not in {"task_name", "batch_size"} for key in task)
        }
        args.annotator_model = tasks_yaml.get("annotator_model", args.annotator_model)
        config_max_tokens = tasks_yaml.get("max_tokens")
        if config_max_tokens is not None:
            args.max_tokens = int(config_max_tokens)
        elif args.max_tokens is not None:
            args.max_tokens = int(args.max_tokens)
    else:
        batch_sizes_list = [
            int(args.batch_size) if args.batch_size != "auto" else args.batch_size
            for _ in range(len(args.tasks.split(",")))
        ]

    if args.df_mcq_data_file is not None:
        task_configs.setdefault("DF_MCQ", {})["data_file"] = args.df_mcq_data_file

    args.df_mcq_data_file = task_configs.get("DF_MCQ", {}).get("data_file")

    # Initialize evaluation tracker
    if args.output_path:
        args.hf_hub_log_args["output_path"] = args.output_path
    evaluation_tracker = setup_evaluation_tracker(args.output_path, args.use_database)

    task_list = args.tasks.split(",")

    # If model_id is provided, lookup model weights location from database
    if args.model_id:
        if not args.use_database:
            raise ValueError("--use_database must be set to use --model_id.")
        try:
            model_name = evaluation_tracker.get_model_attribute_from_db(args.model_id, "weights_location")
            args.model_args = update_model_args_with_name(args.model_args or "", model_name)
            logger.info(f"Retrieved model name from database: {model_name}")
        except Exception as e:
            logger.error(f"Failed to retrieve model name from database: {str(e)}")
            sys.exit(1)
        if not args.overwrite_database:
            task_list = [
                task for task in task_list if not evaluation_tracker.check_if_already_done(task, args.model_id)
            ]
            if len(task_list) == 0:
                logger.info("All tasks passed in were found in the database.")
                exit()
    elif args.model_name:
        model_name = args.model_name
        args.model_args = update_model_args_with_name(args.model_args or "", model_name)

    args.model_args = ensure_local_hf_snapshot(args.model, args.model_args)

    # Initialize tasks
    task_manager = InstructTaskManager(
        annotator_model=args.annotator_model,
        max_tokens=int(args.max_tokens) if args.max_tokens else None,
        debug=args.debug,
        seed=args.seed,
        task_list=task_list,
        task_configs=task_configs,
        system_instruction=args.system_instruction,
    )
    pretrain_task_manager = PretrainTaskManager(args.verbosity, include_path=args.include_path)

    logger.info(f"Selected Tasks: {[task for task in task_list]}")

    # Only check for OpenAI API keys if at least one task requires an annotator model
    # TODO: Should we just skip the evaluation that requires the annotator model if the annotator model is not set or fail completely?
    if args.annotator_model in LIST_OPENAI_MODELS and any(
        task_manager.requires_annotator_model(task) for task in task_list
    ):
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError(
                f"Please set OPENAI_API_KEY to allow usage of {args.annotator_model}"
                f"to evaluate the following tasks: {[task for task in task_list if task_manager.requires_annotator_model(task)]}"
            )

    # Check if any task is not in either task manager
    if any(task not in task_manager.tasks and task not in pretrain_task_manager.all_tasks for task in task_list):
        raise ValueError(
            f"The following tasks could not be found: {[task for task in task_list if task not in task_manager.tasks and task not in pretrain_task_manager.all_tasks]}"
        )

    # Initialize model
    logger.info("Initializing model '%s'...", args.model)
    heartbeat_stop, heartbeat_start, heartbeat_thread = start_progress_heartbeat(
        f"Model initialization for {args.model}",
    )
    try:
        lm = initialize_model(args.model, args.model_args, batch_size=args.batch_size)
    except Exception as e:
        logger.error(f"Failed to initialize model: {str(e)}")
        sys.exit(1)
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=1.0)

    logger.info(
        "Model initialization finished in %.1fs",
        time.time() - heartbeat_start,
    )

    # Log experiment configuration
    if evaluation_tracker is not None:
        evaluation_tracker.general_config_tracker.log_experiment_args(
            model_source=args.model,
            model_args=args.model_args,
            system_instruction=args.system_instruction,
            chat_template=lm.chat_template(args.apply_chat_template),
            fewshot_as_multiturn=args.fewshot_as_multiturn,
        )

    # Initialize logging and environment
    eval_logger = logger
    eval_logger.setLevel(getattr(logging, f"{args.verbosity}"))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Setup wandb logging if requested
    wandb_logger = None
    if args.wandb_args:
        wandb_logger = WandbLogger(**parse_mapping_arg(args.wandb_args))

    # Run evaluation
    results = evaluate(
        lm=lm,
        task_manager=task_manager,
        pretrain_task_manager=pretrain_task_manager,
        task_list=task_list,
        batch_sizes_list=batch_sizes_list,
        verbosity=args.verbosity,
        args=args,
    )

    # Add metadata to results
    if lm.rank == 0:
        add_results_metadata(results, batch_sizes_list, args, lm)
        handle_evaluation_output(results, args, evaluation_tracker, wandb_logger)

    if dist.is_initialized():
        dist.destroy_process_group()


def setup_evaluation_tracker(output_path: str, use_database: bool) -> DCEvaluationTracker:
    """
    This function initializes a DCEvaluationTracker instance with the specified
    configuration for either file-based or database storage of evaluation results.

    Args:
        output_path (str): The file system path where evaluation results will be saved.
            For file-based storage, this will be the directory path. For database
            storage, this could be the connection string or database path.
        use_database (bool): If True, uses database storage for results.
            If False, uses file-based storage.

    Returns:
        DCEvaluationTracker: A configured instance of the evaluation tracker
            ready to record and manage DCF evaluation results
    """
    return DCEvaluationTracker(output_path, use_database)


def initialize_model(
    model: Union[str, LM],
    model_args: Optional[Union[str, Dict[str, Any]]] = None,
    device: Optional[str] = None,
    batch_size: Optional[int] = None,
) -> LM:
    """
    Initialize the language model based on provided configuration.

    Args:
        model (Union[str, LM]):
            Either a string identifier for the model to load from registry,
            or an already instantiated LM object.
        model_args (Optional[Union[str, Dict[str, Any]]], optional):
            Additional arguments for model initialization as a string or dict.
            Only used if model is provided as a string. Defaults to None.
        device (Optional[str], optional):
            Device to load the model on (e.g., 'cuda', 'cpu'). Defaults to None.

    Returns:
        LM:
            Initialized language model instance with configured parameters
            and a sanitized model identifier.
    """
    if isinstance(model, str):
        if model_args is None:
            model_args = ""

        ensure_vllm_model_compatibility(model, model_args)

        config = {
            "device": device,
        }

        if isinstance(model_args, dict):
            if batch_size is not None and "batch_size" not in model_args:
                model_args = dict(model_args)
                model_args["batch_size"] = batch_size
        else:
            if "batch_size" not in model_args:
                if batch_size is not None:
                    model_args += f",batch_size={batch_size}"

        model_cls = lm_eval.api.registry.get_model(model)
        if isinstance(model_args, dict):
            lm = model_cls.create_from_arg_obj(
                model_args,
                config,
            )
        else:
            lm = model_cls.create_from_arg_string(
                model_args,
                config,
            )
    else:
        lm = model

    lm.model_identifier = sanitize_model_name(f"model_{model}_model_args_{model_args}")
    return lm


def add_results_metadata(results: Dict, batch_sizes_list: List[int], args: argparse.Namespace, lm: LM) -> None:
    """
    Add metadata and configuration to results.

    Args:
        results (Dict):
            Dictionary of evaluation results to be augmented with metadata.
            The function will modify this dictionary in-place to add
            configuration and runtime information.
        batch_sizes_list (List[int]):
            List of batch sizes for each task.
        args (argparse.Namespace):
            Command line arguments containing runtime configuration
            and parameters used during evaluation.
        lm (LM):
            Language model instance, used to extract model-specific
            configuration and parameters.

    Returns:
        None:
            The function modifies the results dictionary in-place.
    """
    results["config"] = {
        "model": (
            args.model
            if isinstance(args.model, str)
            else args.model.config._name_or_path
            if hasattr(args.model, "config")
            else type(args.model).__name__
        ),
        "model_args": args.model_args,
        "tasks": args.tasks,
        "batch_sizes": batch_sizes_list,
        "device": args.device,
        "use_cache": args.use_cache,
        "limit": args.limit,
        "annotator_model": args.annotator_model,
        "max_tokens": args.max_tokens if args.max_tokens is not None else "default",
        "df_mcq_data_file": args.df_mcq_data_file,
        "enable_thinking": args.enable_thinking,
        "reasoning_effort": args.reasoning_effort,
        "shuffle_eval_samples": args.shuffle_eval_samples,
        "eval_sample_shuffle_seed": args.eval_sample_shuffle_seed,
        # "bootstrap_iters": args.bootstrap_iters,
        "gen_kwargs": args.gen_kwargs,
        "random_seed": args.seed[0],
        "numpy_seed": args.seed[1],
        "torch_seed": args.seed[2],
        "fewshot_seed": args.seed[3],
    }

    if lm.__class__.__name__ == "HFLM" or lm.__class__.__module__.endswith("huggingface"):
        results["config"].update(lm.get_model_info())

    results["git_hash"] = get_git_commit_hash()
    results["date"] = time.time()
    add_env_info(results)
    add_tokenizer_info(results, lm)


def handle_evaluation_output(
    results: Dict,
    args: argparse.Namespace,
    evaluation_tracker: EvaluationTracker,
    wandb_logger: Optional[WandbLogger] = None,
) -> None:
    """
    Handle evaluation output, including logging and saving results.

    Args:
        results (Dict):
            Dictionary containing evaluation results for different tasks.
            Expected to map task names to their respective metric dictionaries.
        args (argparse.Namespace):
            Command line arguments containing configuration settings like
            output paths and logging preferences.
        evaluation_tracker (EvaluationTracker):
            Tracker object that maintains state and history of evaluation runs,
            used for metrics aggregation and progress monitoring.
        wandb_logger (Optional[WandbLogger], optional):
            Weights & Biases logger instance for experiment tracking and
            visualization. If None, W&B logging is disabled. Defaults to None.

    Returns:
        None:
            Function handles outputs via side effects (logging, saving files)
            rather than returning values.
    """
    if args.log_samples:
        samples = results.pop("samples", {})

    dumped = json.dumps(
        results,
        indent=2,
        default=handle_non_serializable_extended,
        ensure_ascii=False,
    )
    if args.show_config:
        print(dumped)

    batch_sizes = ",".join(map(str, results["config"]["batch_sizes"]))

    if wandb_logger:
        try:
            wandb_logger.post_init(results)
            wandb_logger.log_eval_result()
            if args.log_samples:
                wandb_logger.log_eval_samples(samples)
        except Exception as e:
            logger.info(f"Logging to Weights and Biases failed due to {e}")

    evaluation_tracker.save_results_aggregated(results=results, samples=samples if args.log_samples else None)
    if args.use_database and not args.debug:
        evaluation_tracker.update_evalresults_db(
            results,
            model_id=args.model_id,
            model_source=args.model,
            model_name=args.model_name,
            creation_location=args.creation_location,
            created_by=args.created_by,
            is_external=args.is_external_model,
        )

    if args.log_samples:
        for task_name, config in results.get("configs", {}).items():
            evaluation_tracker.save_results_samples(task_name=task_name, samples=samples[task_name])

    logger.info(
        f"Eval arugments: {args.model} ({args.model_args}), gen_kwargs: ({args.gen_kwargs}), "
        f"limit: {args.limit}, num_fewshot: {args.num_fewshot}, annotator_model: {args.annotator_model}, "
        f"batch_size: {args.batch_size}{f' ({batch_sizes})' if batch_sizes else ''}"
    )

    if wandb_logger:
        wandb_logger.run.finish()


if __name__ == "__main__":
    cli_evaluate()

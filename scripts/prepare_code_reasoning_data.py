#!/usr/bin/env python3
"""Prepare pinned CodeMind IER and the official USACO307 bronze subset.

Run --help and each subcommand's --help for the source paths. No model is loaded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.chat_benchmarks.CodeMindIER.official_prompt import create_prompt_gpt_codeqwen

CODEMIND_REVISION = "0bd420121e146472987e7da2e5f04185f0ed0cf2"
USACO_REVISION = "46f18c8eebaa34c42b0ac1556562a2b52289d383"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prepare_codemind(source_dir, source_dataset, revision=CODEMIND_REVISION):
    source_dir = Path(source_dir)
    actual_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source_dir, text=True).strip()
    if actual_revision != revision:
        raise ValueError(f"Expected CodeMind checkout {revision}, got {actual_revision}")
    directory = source_dir / "dataset" / source_dataset
    if source_dataset == "Avatar":
        directory /= "Avatar-Python"
    records = []
    for folder in sorted(directory.iterdir()):
        if not folder.is_dir():
            continue
        paths = [folder / name for name in ("main.py", "input.txt", "output.txt")]
        if not all(path.is_file() for path in paths):
            raise ValueError(f"Incomplete IER record: {folder}")
        code, code_input, answer = [path.read_text(encoding="utf-8").strip("\n") for path in paths]
        # Upstream's GPT prompt has a function-return branch for humaneval and
        # cruxeval, but no classeval branch; use the same return-value template.
        prompt_dataset = "humaneval" if source_dataset == "classeval" else source_dataset
        prompt = create_prompt_gpt_codeqwen(code, code_input, prompt_dataset, "Python")
        records.append({
            "id": f"{source_dataset}:{folder.name}", "source_id": folder.name,
            "language": "Python", "prompt": prompt, "answer": answer,
            "provenance": {
                "benchmark": "CodeMindIER", "source_dataset": source_dataset,
                "revision": revision, "record_sha256": digest([code, code_input, answer]),
                "prompt_variant": "gpt_codeqwen_function_return" if source_dataset == "classeval" else "gpt_codeqwen",
            },
        })
    if not records:
        raise ValueError(f"No CodeMind IER records in {directory}")
    return records


def read_usaco_rows(dataset_path, problem_dict_path=None):
    dataset_path = Path(dataset_path)
    if dataset_path.is_dir():
        from datasets import load_from_disk
        dataset = load_from_disk(str(dataset_path))
        if hasattr(dataset, "keys"):
            if len(dataset) != 1:
                raise ValueError("Select the saved usaco307 dataset, not a multi-split dataset")
            dataset = next(iter(dataset.values()))
        rows = [dict(row) for row in dataset]
    else:
        with dataset_path.open(encoding="utf-8") as handle:
            if dataset_path.suffix == ".jsonl":
                rows = [json.loads(line) for line in handle if line.strip()]
            else:
                value = json.load(handle)
                rows = list(value.values()) if isinstance(value, dict) else value
    if len(rows) != 307:
        raise ValueError(f"Expected the paper's usaco307 dataset (307 problems), got {len(rows)}")
    if problem_dict_path:
        metadata = json.loads(Path(problem_dict_path).read_text(encoding="utf-8"))
        rows = [{**metadata[str(row["problem_id"])], **row} for row in rows]
    return rows


def prepare_usaco(rows, tests_dir, revision=USACO_REVISION):
    """Preserve official stdout.strip equality and all official test cases."""
    tests_dir = Path(tests_dir)
    records = []
    source_digest = digest(rows)
    for row in rows:
        if row["problem_level"].lower() != "bronze":
            continue
        problem_id = str(row["problem_id"])
        tests = []
        for number in range(1, int(row["num_tests"]) + 1):
            folder = tests_dir / problem_id
            input_path, output_path = folder / f"{number}.in", folder / f"{number}.out"
            if not input_path.is_file():
                input_path, output_path = folder / f"I.{number}", folder / f"O.{number}"
            if not input_path.is_file() or not output_path.is_file():
                raise FileNotFoundError(f"Missing official USACO test {problem_id}/{number} in {folder}")
            tests.append({"input": input_path.read_text(encoding="utf-8"),
                          "output": output_path.read_text(encoding="utf-8")})
        if not tests:
            raise ValueError(f"No tests for {problem_id}")
        runtime_limit, memory_limit = float(row["runtime_limit"]), int(row["memory_limit"])
        if runtime_limit <= 0 or memory_limit <= 0:
            raise ValueError(f"Invalid resource limits for {problem_id}")
        prompt = (
            "Solve the following USACO problem in Python 3. Reason through the solution and put the complete "
            "program in one ```python code block. Use only the Python standard library. Read input from "
            "standard input and write the answer to standard output, even if the statement mentions filenames.\n\n"
            + row["description"]
        )
        records.append({
            "id": problem_id, "problem_id": problem_id, "problem_level": "bronze",
            "prompt": prompt, "tests": tests, "num_tests": len(tests),
            "runtime_limit": runtime_limit, "memory_limit": memory_limit,
            "provenance": {
                "benchmark": "USACO", "source_dataset": "usaco307", "revision": revision,
                "source_records_sha256": source_digest, "tests_sha256": digest(tests),
                "source_url": "https://github.com/princeton-nlp/USACO#data",
                "prompt_variant": "python_stdin_single_turn",
            },
        })
    if not records:
        raise ValueError("No bronze problems in the supplied official data")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    codemind = commands.add_parser("codemind", help="Read the pinned official CodeMind checkout")
    codemind.add_argument("--source-dir", required=True, help="CodeMind checkout at " + CODEMIND_REVISION)
    codemind.add_argument("--source-dataset", choices=["Avatar", "humaneval", "cruxeval", "classeval"], default="Avatar")
    codemind.add_argument("--output", required=True)
    usaco = commands.add_parser("usaco", help="Read downloaded official usaco307 and its tests")
    usaco.add_argument("--dataset-path", required=True, help="Official saved HF data/datasets/usaco307 or its JSON/JSONL export")
    usaco.add_argument("--problem-dict", help="Optional official metadata JSON keyed by problem_id")
    usaco.add_argument("--tests-dir", required=True, help="Directory containing <problem_id>/<number>.in/.out or I.<number>/O.<number>")
    usaco.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "codemind":
        records = prepare_codemind(args.source_dir, args.source_dataset)
    else:
        records = prepare_usaco(read_usaco_rows(args.dataset_path, args.problem_dict), args.tests_dir)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(target), "num_records": len(records), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()

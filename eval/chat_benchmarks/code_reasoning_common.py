"""Data selection and bounded Python execution for the new code benchmarks.

These helpers do not modify any of the existing benchmark protocols.
"""

import json
import hashlib
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise ValueError(f"No evaluation records in {path}")
    return records


def file_sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def select_records(records, limit=None, sample_ids=None, group_key="id"):
    """Select whole ID groups, preserving source order (never truncate a group)."""
    if limit is not None and (isinstance(limit, bool) or int(limit) != limit or limit <= 0):
        raise ValueError("limit must be a positive integer")
    available = list(dict.fromkeys(str(row[group_key]) for row in records))
    if sample_ids is not None:
        if isinstance(sample_ids, str):
            sample_ids = json.loads(Path(sample_ids).read_text(encoding="utf-8"))
        requested = {str(value) for value in sample_ids}
        missing = requested.difference(available)
        if missing:
            raise ValueError(f"Unknown {group_key} values: {sorted(missing)}")
        available = [value for value in available if value in requested]
    if limit is not None:
        available = available[:int(limit)]
    chosen = set(available)
    result = [dict(row) for row in records if str(row[group_key]) in chosen]
    ids = [str(row["id"]) for row in result]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evaluation record IDs")
    if not result:
        raise ValueError("Evaluation selection is empty")
    return result


def run_python(program, stdin="", timeout=5.0, memory_mb=512, max_output_bytes=1024 * 1024):
    """Run a Python program in a fresh interpreter, with per-run resource limits.

    Use inside the evaluation container for untrusted model completions. A
    subprocess and resource limits alone are not an operating-system sandbox.
    """
    if timeout <= 0 or memory_mb <= 0:
        raise ValueError("Execution limits must be positive")
    with tempfile.TemporaryDirectory(prefix="evalchemy-code-") as directory:
        path = Path(directory)
        (path / "main.py").write_text(program, encoding="utf-8")
        # Set limits in the child, avoiding preexec_fn in evalchemy's threaded scorer.
        bootstrap = (
            "import resource\n"
            f"resource.setrlimit(resource.RLIMIT_AS, ({int(memory_mb * 1_000_000)},) * 2)\n"
            f"resource.setrlimit(resource.RLIMIT_CPU, ({max(1, math.ceil(timeout))},) * 2)\n"
            f"resource.setrlimit(resource.RLIMIT_FSIZE, ({int(max_output_bytes)},) * 2)\n"
            "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
            "with open('main.py', encoding='utf-8') as source:\n"
            "    code = compile(source.read(), 'main.py', 'exec')\n"
            "exec(code, {'__name__': '__main__', '__file__': 'main.py'})\n"
        )
        (path / "runner.py").write_text(bootstrap, encoding="utf-8")
        with (path / "stdin").open("w+", encoding="utf-8") as input_file, \
                (path / "stdout").open("w+", encoding="utf-8") as output_file, \
                (path / "stderr").open("w+", encoding="utf-8") as error_file:
            input_file.write(stdin)
            input_file.seek(0)
            process = subprocess.Popen(
                [sys.executable, "-I", str(path / "runner.py")],
                cwd=directory, stdin=input_file, stdout=output_file, stderr=error_file,
                env={"PATH": os.defpath, "LANG": "C.UTF-8"},
                start_new_session=True,
            )
            status = "completed"
            try:
                process.wait(timeout=timeout)
                if process.returncode:
                    status = "runtime_error"
            except subprocess.TimeoutExpired:
                status = "timeout"
            finally:
                # Also reap any descendants after the parent has already exited.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            output_file.seek(0)
            error_file.seek(0)
            return {
                "status": status, "returncode": process.returncode,
                "stdout": output_file.read(max_output_bytes),
                "stderr": error_file.read(min(max_output_bytes, 4096)),
            }


def validate_prepared_records(records, benchmark, revision, source_dataset=None):
    for row in records:
        source = row.get("provenance", {})
        if source.get("benchmark") != benchmark:
            raise ValueError(f"Expected prepared {benchmark} records; run prepare_code_reasoning_data.py")
        if source.get("revision") != revision:
            raise ValueError(f"Dataset revision mismatch: expected {revision}, got {source.get('revision')}")
        if source_dataset is not None and source.get("source_dataset") != source_dataset:
            raise ValueError(f"Expected source_dataset={source_dataset}")

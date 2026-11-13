# USACO307 bronze

Task ID: `USACOBronze`. One-turn Python generation over the **123 bronze problems**
(1,367 official test cases) in the paper's **usaco307** dataset. No retrieval, refinement, external submissions or
agent tools are used. This is separate from the larger 484-question `usaco_v2`.

Download the official data archive linked in the
[USACO repository](https://github.com/princeton-nlp/USACO/tree/46f18c8eebaa34c42b0ac1556562a2b52289d383#data).
The approximately 2 GB archive currently contains
`data_copy/datasets/usaco_subset307_dict.json` and tests under
`data_copy/datasets/usaco_v3/tests/`. From evalchemy:

```bash
python scripts/prepare_code_reasoning_data.py usaco \
  --dataset-path /path/to/data_copy/datasets/usaco_subset307_dict.json \
  --tests-dir /path/to/data_copy/datasets/usaco_v3/tests \
  --output data/code_reasoning/USACOBronze.jsonl
```

The official JSON dictionary already has `description`, `problem_level`,
`runtime_limit`, `memory_limit`, `num_tests` and `problem_id`. Preparation verifies
307 input problems, selects bronze, and requires **every** declared test file
(`<problem_id>/1.in`, `1.out`, ... or `I.1`, `O.1`, ...). Tests are embedded for
portable offline execution; source records and test contents get SHA-256 fingerprints.
The code revision above identifies the protocol, while those fingerprints identify
the archive contents (the upstream Drive archive is not versioned).
Saved HF dataset directories are also supported; `--problem-dict` can supply
missing official metadata when preparing from such a directory.

```yaml
tasks:
  - task_name: USACOBronze
    dataset_path: data/code_reasoning/USACOBronze.jsonl
    n_repeat: 1
    max_tokens: 4096
    temperature: 0.0
```

The prompt asks for a complete Python standard-library program with stdin/stdout
even when the original statement names files. This prompt variant is explicitly
recorded as `python_stdin_single_turn`. The last Python code block is executed once
per official test in a fresh child interpreter, with the supplied time limit and
memory limit (MB). As in the official judge, outputs compare using `stdout.strip()`;
all test cases must pass. `timeout` can explicitly override the per-test time limit,
but comparisons should use the same limit. `pass@1`/`accuracy_avg` are average
whole-problem correctness, not fractions of tests passed.

The subprocess has wall/CPU, memory and output-file limits and receives no parent
environment secrets. Run it inside the code-evaluation container; these controls
alone do not form an OS sandbox. Timeouts/invalid code/wrong outputs score zero with
an explicit status; missing tests, malformed datasets, and grader startup failures
raise errors. `sample_ids` accepts a JSON-array filename/list of official problem IDs;
unknown IDs and empty selections fail. `limit` selects source-order whole problems.

Unit tests cover correct/wrong programs, stdin, strict output comparison, timeouts,
missing tests and data preparation. Preparation and loader validation were also
run against all 123 official bronze problems and all 1,367 test cases. The official
archive is not silently replaced with a third-party mirror.

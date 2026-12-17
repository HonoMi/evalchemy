# LiveCodeBench test output prediction

Task ID: `LiveCodeBenchTestOutput`. This is the official **test output prediction**
scenario, not code generation or the separate code-execution scenario.

- Data: [`livecodebench/test_generation`](https://huggingface.co/datasets/livecodebench/test_generation),
  revision `6f3ac40bbecf81eba15899139d279b077f2816fd` (442 test rows, 182 questions,
  contest dates 2023-05-07 through 2024-03-02). It is not a rolling generation release.
- Protocol: [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench/tree/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24),
  generic chat prompt, assertion extraction, Python-expression equality against JSON gold.
- `pass@1` / `accuracy_avg`: average correctness over test rows and generated samples,
  on the 0–1 scale. Repeated samples are averaged; this is not best-of-N.

The model does not receive an execution tool. The **grader** evaluates the assertion
RHS in a fresh bounded Python subprocess to preserve upstream behavior, including
expressions such as `[1] * 3`. It does not execute the supplied function. Run this
task inside the code-evaluation container; subprocess limits are not an OS sandbox.

```yaml
tasks:
  - task_name: LiveCodeBenchTestOutput
    start_date: '2023-09-01'
    end_date: '2024-03-02'
    n_repeat: 1
    max_tokens: 4096
    temperature: 0.0
```

Both date bounds are inclusive. Empty selections fail. `dataset_path` optionally
reads a local JSONL export with the original HF schema. `revision` labels the data
revision. `sample_ids` accepts a list or JSON-array filename of `question_id:test_id`
values; unknown IDs fail. `limit` selects source-order test rows after date/ID
filtering. `timeout` is the grader's per-response wall timeout in seconds (default 3).
An invalid prediction, execution failure or timeout scores zero; invalid gold data,
missing files and runner startup failures raise errors. Raw generations, per-sample
judgments, selected IDs, dates and source revision are included in the result.


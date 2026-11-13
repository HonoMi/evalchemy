# CodeMind independent execution reasoning

Task ID: `CodeMindIER`. This implements the **IER protocol over a named source
dataset**, not an unspecified aggregate called “CodeMind”. Default: Avatar/Python
(86 cases). Available sources in the pinned release: `Avatar` (86), `humaneval`
(486), `cruxeval` (800), `classeval` (400). Language is currently Python.

Use the [official repository](https://github.com/Intelligent-CAT-Lab/CodeMind/tree/0bd420121e146472987e7da2e5f04185f0ed0cf2)
at revision `0bd420121e146472987e7da2e5f04185f0ed0cf2`:

```bash
git clone https://github.com/Intelligent-CAT-Lab/CodeMind.git /path/to/CodeMind
git -C /path/to/CodeMind checkout 0bd420121e146472987e7da2e5f04185f0ed0cf2
python scripts/prepare_code_reasoning_data.py codemind \
  --source-dir /path/to/CodeMind --source-dataset Avatar \
  --output data/code_reasoning/CodeMindIER-Avatar.jsonl
```

Run from the evalchemy directory. Preparation checks the checkout revision, reads
`main.py`, `input.txt`, `output.txt` (never executes them), and preserves source IDs
and SHA-256 content fingerprints. Missing record files fail instead of disappearing
from the denominator.

```yaml
tasks:
  - task_name: CodeMindIER
    source_dataset: Avatar
    dataset_path: data/code_reasoning/CodeMindIER-Avatar.jsonl
    n_repeat: 1
    temperature: 0.0
```

The model receives the provided code and input and predicts the output without an
execution tool. The adapter uses upstream's GPT/CodeQwen one-shot IER prompt and
`<<<Output>>>` parser. Scoring follows upstream `get_result` normalization (spaces,
newlines, quote style, one surrounding quote/backtick); it is not Python `eval`.
Raw outputs and per-case outcomes remain available. `accuracy_avg` is case accuracy
averaged over repetitions, on the 0–1 scale.

The upstream GPT template has no `classeval` branch. This adapter explicitly uses
its existing function-return template for ClassEval, recorded as
`gpt_codeqwen_function_return` in provenance; do not label this as an unmodified
upstream ClassEval prompt. The `cruxeval` source overlaps CRUXEval; default Avatar
avoids counting the same CRUX cases twice in the main suite.

`sample_ids` accepts source-prefixed IDs (`Avatar:atcoder_...`) as a list or JSON-array
path, and `limit` selects whole source-order cases. Prepared records must match
`revision`, `source_dataset` and `language`; mismatches and empty data raise errors.


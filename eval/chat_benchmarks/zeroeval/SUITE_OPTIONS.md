# Optional ZebraLogic suite settings

`ZeroEvalBenchmark` still defaults to the existing private-solution path and
the same task list, prompts, generation settings, scorer and result keys.
The following constructor arguments opt into public data and reproducible
subsets; they do not register a new Zebra task alias.

```json
{
  "tasks": ["zebra-grid"],
  "zebra_solution_source": "public",
  "zebra_report_breakdown": true,
  "zebra_public_revision": "2f94a445d7079f20146f5443e2606049de8543e0",
  "limit": 100,
  "selection_seed": 0,
  "selection_manifest_path": "/path/to/run/zebra_selection.json"
}
```

`zebra_solution_source` accepts `private` (default) or `public`. Public mode
loads both questions and solutions from the pinned `allenai/ZebraLogicBench`
`grid_mode` test split. It feeds those solutions into the existing cell parser
and puzzle scorer. Public mode does not access the private dataset.

`limit` defaults to `None`. When specified it must be a positive integer. IDs
are ordered by SHA256 of `selection_seed:id` before taking the limit, so
subset selection is stable under dataset row reordering. A limit covering the
whole dataset preserves its original order, as does the common selection helper.
Alternatively, `sample_ids`
can supply an explicit nonempty list of unique IDs; missing IDs raise an error.
An accompanying limit truncates that explicit order. Existing debug and
start/end index settings are applied after this selection.

`zebra_report_breakdown` defaults to false. When true, additional `easy`, `hard`
and `size_NxM` accuracy/count keys are emitted, using the scorer's existing
easy/hard size partition. Accuracies retain ZeroEval's 0–100 scale. An empty
difficulty group in an opt-in subset has NaN accuracy and count zero. Scores
continue to count malformed answers as unsolved puzzles.

The selected IDs and public source revision are available as
`benchmark.dataset_manifest`. `selection_manifest_path`, when specified, writes
the same information as JSON. No additional artifact is written by default.

Focused checks:

```bash
python -m unittest discover -s eval/chat_benchmarks/zeroeval/tests
```

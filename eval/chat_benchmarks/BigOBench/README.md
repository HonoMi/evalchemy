# BigO(Bench) complexity prediction

Task ID: `BigOBench`; `dimension: time | space | both` (default `both`). Only
complexity prediction is implemented, not constrained code generation or ranking.

Data: [`facebook/BigOBench`](https://huggingface.co/datasets/facebook/BigOBench),
revision `4eaa570861b819eded824ac7f4e5e70f7a63c008`. The time file has 640 solutions
for 311 problems; space has 636 solutions for 308 problems. Downloads are approximately
83 MB and 203 MB, including tests; only prompt-relevant fields are kept in results.

The time/space prompts, output extraction, complexity-equivalence rules and ordering
follow [upstream revision bf7fc2c1e03bd1bb25cc85d15efc734f09e474b9](https://github.com/facebookresearch/BigOBench/tree/bf7fc2c1e03bd1bb25cc85d15efc734f09e474b9).
`official_complexity.py` and `prompts.json` are isolated upstream components; their
license is retained in `LICENSE.upstream`. No code execution or LLM judge is used.

The primary metrics retain the official **0–100** scale:

- `complexity_prediction/{time,space}/pass_at_1`: average samples within each
  complexity class, classes within each problem, then problems.
- `.../best_at_1`: the best complexity class per problem, using upstream ordering.
- `.../all_at_1`: all classes correct in the same sample, averaged over problems.

`accuracy_avg` is the mean of the selected dimension macro scores divided by 100;
report the separate official metrics when comparing to BigO(Bench) results.
`micro_accuracy_avg` is a supplementary row average. It is not the benchmark's
primary macro metric. `run_stats` retains the per-repetition row counts.

```yaml
tasks:
  - task_name: BigOBench
    dimension: both
    n_repeat: 1
    temperature: 0.0
```

`dataset_path` optionally names a directory containing the original
`time_complexity_test_set.jsonl` and/or `space_complexity_test_set.jsonl`.
`sample_ids` accepts a list or JSON-array file of **problem IDs**. `limit` selects
whole source-order problems, retaining every solution and complexity class of the
selected problem in each requested dimension. Partial datasets are explicitly
identified by their selected IDs and problem counts in results.
Missing files/fields and empty selections raise errors; an unparsable model answer
scores zero. The original upstream extraction/equality semantics are preserved,
including their limitations, to avoid silently changing the benchmark.

One observed upstream limitation: time solutions `1935_144` and `1180_626` have
gold text `O(n+m)log(n+m)`, whose final logarithmic factor is outside the `O(...)`
match. Returning those labels verbatim is scored incorrect by the official parser.
The all-gold-label smoke check therefore scores time macro **99.732047%**, space
**100%**. This adapter intentionally retains the pinned scorer behavior.

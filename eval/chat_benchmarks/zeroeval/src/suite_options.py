"""Opt-in dataset selection for reproducible ZeroEval suites."""

from eval.sample_selection import select_examples


ZEBRA_PUBLIC_REVISION = "2f94a445d7079f20146f5443e2606049de8543e0"


def select_dataset(dataset, id_name, limit=None, selection_seed=0, sample_ids=None):
    """Select explicit IDs or a stable hash-ranked subset, independent of row order."""
    if limit is None and sample_ids is None:
        return dataset
    ids = [str(row[id_name]) for row in dataset]
    if len(set(ids)) != len(ids):
        raise ValueError("Subset selection requires unique sample IDs")
    by_id = {sample_id: index for index, sample_id in enumerate(ids)}
    if sample_ids is not None:
        selected = [str(sample_id) for sample_id in sample_ids]
        if not selected or len(set(selected)) != len(selected):
            raise ValueError("sample_ids must be nonempty and unique")
        missing = set(selected) - set(by_id)
        if missing:
            raise ValueError(f"Unknown sample_ids: {sorted(missing)}")
    else:
        selected = [
            item["id"] for item in select_examples(
                [{"id": sample_id} for sample_id in ids],
                limit=limit, selection_seed=selection_seed,
            )
        ]
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        selected = selected[:limit]
    return dataset.select([by_id[sample_id] for sample_id in selected])

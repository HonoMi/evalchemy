"""Stable, opt-in example selection. No-op defaults preserve legacy ordering."""
import hashlib
import json


def select_examples(examples, limit=None, selection_seed=0, id_key="id"):
    if limit is None:
        return examples
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer or None")
    if limit >= len(examples):
        return examples
    def key(item):
        value = item.get(id_key)
        if value is None:
            value = json.dumps(item, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(f"{selection_seed}:{value}".encode()).hexdigest()
    return sorted(examples, key=key)[:limit]

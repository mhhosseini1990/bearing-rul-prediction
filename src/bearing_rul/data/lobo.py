"""Reproducible, metadata-only leave-one-bearing-out assignments."""

from collections import Counter
from itertools import combinations

PARTITIONS = ("train", "val", "test")


def verify_partition(split, bearing_ids):
    train, val, test = (split[name] for name in PARTITIONS)
    if (len(train), len(val), len(test)) != (len(bearing_ids) - 3, 2, 1):
        raise ValueError("Invalid LOBO partition counts")
    assigned = [*train, *val, *test]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(bearing_ids):
        raise ValueError("Duplicate, overlapping, missing or unexpected bearing assignments")


def verify_lobo(folds, bearing_ids):
    for split in folds.values():
        verify_partition(split, bearing_ids)
    tested = Counter(split["test"][0] for split in folds.values())
    if tested != Counter(bearing_ids):
        raise ValueError("Each bearing must appear exactly once as outer test")


def build_lobo(bearings):
    """Choose validation bearings using only source, condition and prior rotation."""
    meta = bearings.set_index("bearing_id")[["dataset_source", "condition"]]
    if not meta.index.is_unique or len(meta) < 4 or meta.isna().any().any():
        raise ValueError("LOBO requires at least four unique eligible bearings with source and condition")
    groups = {bearing: (source, condition) for bearing, source, condition in meta.itertuples()}
    ids = sorted(groups)
    sources = {source for source, _ in groups.values()}
    usage = Counter()
    folds = {}
    for i, test in enumerate(ids, 1):
        remaining = set(ids) - {test}

        def rank(pair):
            train_groups = {groups[bearing] for bearing in remaining.difference(pair)}
            val_groups = {groups[bearing] for bearing in pair}
            return (
                len(sources - {source for source, _ in train_groups}),
                len(sources - {source for source, _ in val_groups}),
                -len(train_groups),
                -len(val_groups),
                max(usage[bearing] for bearing in pair),
                sum(usage[bearing] for bearing in pair),
                pair,
            )

        val = min(combinations(sorted(remaining), 2), key=rank)
        usage.update(val)
        folds[f"fold_{i:02}"] = {"train": sorted(remaining.difference(val)), "val": list(val), "test": [test]}
    verify_lobo(folds, ids)
    return folds

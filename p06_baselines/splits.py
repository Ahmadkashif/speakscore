"""Who may be in training when a clip is tested. The most important file here.

What it is: functions that return [(training rows, test rows), ...].
Why it exists in a voice agent: a new caller is never in the training set. If
the same speaker sits on both sides, the test asks an easier question than
real life does.
Deck slides: "Random or new speakers", "Break it".
"""
from __future__ import annotations

import numpy as np

Folds = list[tuple[np.ndarray, np.ndarray]]


def _from_labels(fold_of_row: np.ndarray) -> Folds:
    return [(np.flatnonzero(fold_of_row != f), np.flatnonzero(fold_of_row == f)) for f in np.unique(fold_of_row)]


# [S7] whole speakers move together
def by_group(group: np.ndarray, k: int, seed: int) -> Folds:
    """k folds in which no group (speaker) is on both sides."""
    names = np.random.default_rng(seed).permutation(np.unique(group))
    if k > len(names):
        raise ValueError(f"{k} folds need at least {k} groups, got {len(names)}")
    fold_of = {name: f for f, part in enumerate(np.array_split(names, k)) for name in part}
    return _from_labels(np.array([fold_of[g] for g in group]))


# [S7] single clips are dealt out, so a speaker's clips land everywhere
def at_random(n: int, k: int, seed: int, sizes: list[int] | None = None) -> Folds:
    """k random folds. `sizes` copies the test sizes of another split, for a fair comparison."""
    sizes = sizes or [len(part) for part in np.array_split(np.arange(n), k)]
    labels = np.repeat(np.arange(len(sizes)), sizes)
    return _from_labels(np.random.default_rng(seed).permutation(labels))


def leave_one_out(group: np.ndarray) -> Folds:
    return _from_labels(group)


def official(split: np.ndarray) -> Folds:
    return [(np.flatnonzero(split == "train"), np.flatnonzero(split == "test"))]


def shared_groups(folds: Folds, group: np.ndarray) -> int:
    """The largest number of groups that sit on both sides of any fold."""
    return max(len(set(group[train]) & set(group[test])) for train, test in folds)

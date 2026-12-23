"""ESC-50: 2,000 five-second sounds, 50 classes, five official folds.

What it is: file list, class and fold. Karol J. Piczak, 2015, CC BY-NC 3.0, so
only numbers from it are published, never a clip or a picture of one.
Why it exists: clips cut from one recording share a fold, so mixing folds leaks.
Four source recordings do have clips in two official folds (9 clips). The folds
are used as published.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from p06_baselines import DATA_DIR

ROOT = DATA_DIR / "esc50"


def load() -> dict:
    listing = ROOT / "meta" / "esc50.csv"
    if not listing.exists():
        raise FileNotFoundError("ESC-50 is not in data/esc50")
    with open(listing) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["filename"])
    names = {int(r["target"]): r["category"] for r in rows}
    return {"paths": [ROOT / "audio" / r["filename"] for r in rows],
            "label": np.array([int(r["target"]) for r in rows]), "fold": np.array([int(r["fold"]) for r in rows]),
            "source": np.array([r["src_file"] for r in rows]), "names": [names[i] for i in range(len(names))]}


def clips_in_two_folds(fold: np.ndarray, source: np.ndarray) -> int:
    """How many clips come from a recording that sits in more than one fold."""
    folds = defaultdict(set)
    for f, s in zip(fold, source):
        folds[s].add(int(f))
    return sum(len(folds[s]) > 1 for s in source)

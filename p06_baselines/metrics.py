"""Scores for classifiers and for the fluency model, with honest intervals.

What it is: accuracy, F1, correlation, within one point, and a bootstrap that
resamples whole speakers.
Why it exists: 20 clips of one speaker are not 20 independent facts. Resampling
clips would make every interval too narrow.
Deck slides: "Always say 8", "The result".
"""
from __future__ import annotations

import numpy as np

from p06_baselines import SCORE_MAX, SCORE_MIN, SEED

BANDS = ((0, 3), (4, 5), (6, 7), (8, 10))      # the four levels in the experts' scoring guide
RESAMPLES = 2_000


def confusion(truth: np.ndarray, guess: np.ndarray, n_classes: int) -> np.ndarray:
    """Rows are the truth, columns the guess."""
    table = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(table, (truth, guess), 1)
    return table


# [S16] precision, recall and F1 from one table
def f1_scores(table: np.ndarray) -> dict[str, float]:
    hits = np.diag(table).astype(float)
    precision = hits / np.maximum(table.sum(axis=0), 1)
    recall = hits / np.maximum(table.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {"macro_f1": float(f1.mean()), "micro_f1": float(hits.sum() / table.sum())}


def classification(truth: np.ndarray, guess: np.ndarray, n_classes: int) -> dict[str, float]:
    return {"accuracy": float(np.mean(truth == guess)), **f1_scores(confusion(truth, guess, n_classes))}


def correlation(truth: np.ndarray, guess: np.ndarray) -> float:
    """Pearson's r. A constant guess has no correlation, reported as nan."""
    a, b = truth - truth.mean(), guess - guess.mean()
    size = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / size) if size > 1e-9 else float("nan")


# [S9] one correlation, taken apart: who is speaking, and which answer of that speaker
def between_and_within(truth: np.ndarray, guess: np.ndarray, speaker: np.ndarray) -> tuple[float, float]:
    """r over the speakers' averages, and r after each speaker's average is taken away."""
    ids = np.unique(speaker, return_inverse=True)[1]
    count = np.bincount(ids)
    t, g = np.bincount(ids, truth) / count, np.bincount(ids, guess) / count
    return correlation(t, g), correlation(truth - t[ids], guess - g[ids])


def whole_score(guess: np.ndarray) -> np.ndarray:
    """Round halves up and stay on the 0 to 10 scale."""
    return np.clip(np.floor(guess + 0.5), SCORE_MIN, SCORE_MAX)


# [S5] within one point, and the same per band of the scoring guide
def within_one(truth: np.ndarray, guess: np.ndarray) -> float:
    return float(np.mean(np.abs(whole_score(guess) - truth) <= 1))


def within_one_by_band(truth: np.ndarray, guess: np.ndarray) -> list[float]:
    masks = [(truth >= low) & (truth <= high) for low, high in BANDS]
    return [within_one(truth[m], guess[m]) if m.any() else float("nan") for m in masks]


def scoring(truth: np.ndarray, guess: np.ndarray) -> dict[str, float]:
    """The fluency report line. `band_average` gives each band the same weight."""
    return {"r": correlation(truth, guess), "within_one": within_one(truth, guess),
            "band_average": float(np.nanmean(within_one_by_band(truth, guess))),
            "mean_error": float(np.mean(np.abs(guess - truth)))}


# [S9] resample speakers, not clips
def speaker_bootstrap(speaker: np.ndarray, statistic, resamples: int = RESAMPLES, seed: int = SEED) -> tuple[float, float]:
    """95% interval of statistic(rows) when whole speakers are drawn with replacement."""
    rows = [np.flatnonzero(speaker == s) for s in np.unique(speaker)]
    rng = np.random.default_rng(seed)
    values = [statistic(np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))]))
              for _ in range(resamples)]
    if np.all(np.isnan(values)):
        return float("nan"), float("nan")
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)

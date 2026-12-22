"""Three errors traced back to measured features.

What it is: for the fluency score, the digits and the everyday sounds, the
features that explain where the chosen model goes wrong.
Why it exists in a voice agent: "it fails on weak readers" is a complaint.
"It fails on weak readers who do not pause" tells you what to measure next.
Deck slides: "Good at who is fluent", "The same pipeline on dogs".
"""
import numpy as np

from p06_baselines import bakeoff, tables

WEAK_SCORE = 4                       # experts' median at or below this
TOO_KIND = 1.5                       # points the model gives too much
SHOWN = ("speaking s", "syllables per s", "pauses", "pause share")


# [S9] weak readers the model likes, next to weak readers it gets
def weak_readers(model: str) -> dict:
    table = tables.load("fluency", features="timing")
    test, guess = bakeoff.load_predictions(bakeoff.Job("fluency", "speaker", model, 0))
    truth, x = table.y[test], table.x[test]
    weak = truth <= WEAK_SCORE
    groups = {"weak, scored too high": weak & (guess - truth > TOO_KIND), "weak, others": weak & (guess - truth <= TOO_KIND),
              "scored 8 or more": truth >= 8}
    return {name: {"clips": int(m.sum()), "no_pause": float(np.mean(x[m, table.names.index("pauses")] == 0)),
                   **{f: float(np.median(x[m, table.names.index(f)])) for f in SHOWN}} for name, m in groups.items()}


# [S12] is a clip nearer to its own class than the classes are to each other?
def class_map(task: str) -> dict:
    table = tables.load(task)
    z = (table.x - table.x.mean(axis=0)) / (table.x.std(axis=0) + 1e-9)
    n = len(np.unique(table.y))
    centre = np.array([z[table.y == c].mean(axis=0) for c in range(n)])
    apart = np.linalg.norm(centre[:, None] - centre[None], axis=2)
    pairs = np.triu_indices(n, 1)
    return {"apart": apart, "sorted": np.sort(apart[pairs]), "mean_apart": float(apart[pairs].mean()),
            "own": float(np.linalg.norm(z - centre[table.y], axis=1).mean())}


def mixups(task: str, model: str, count: int = 6) -> tuple[dict, list[tuple[int, int, int, int]]]:
    """The commonest mix-ups, and how near the two classes are (rank 1 = the nearest pair of all)."""
    table, where = tables.load(task), class_map(task)
    test, guess = bakeoff.load_predictions(bakeoff.Job(task, bakeoff.PROTOCOLS[task][-1], model, 0))
    n = len(where["apart"])
    wrong = np.zeros((n, n), dtype=int)
    np.add.at(wrong, (table.y[test].astype(int), guess.astype(int)), 1)
    np.fill_diagonal(wrong, 0)
    rows = [(int(i // n), int(i % n), int(wrong.flat[i])) for i in np.argsort(-wrong.ravel(), kind="stable")[:count]]
    return where, [(a, b, k, 1 + int(np.sum(where["sorted"] < where["apart"][a, b]))) for a, b, k in rows]

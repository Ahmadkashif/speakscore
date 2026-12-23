"""Every model on every dataset, tuned inside the training rows and scored once.

What it is: outer folds decide what is tested. Inner folds, cut from the
training rows only, choose the settings. Then the model is refitted and scored.
Why it exists: a setting picked with the test clips in view is a leak too.
Deck slides: "One pipeline", "The result", "Digits, two ways", "Fifty sounds".
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.feature_selection import f_regression

from p06_baselines import OUTPUT_DIR, SEED, metrics, splits, tables, zoo
from p06_baselines.pool import run_jobs, work_path

PROTOCOLS = {"fsdd": ("official", "speaker-out"), "esc50": ("official folds",), "commands": ("official",),
             "fluency": ("random", "speaker", "official")}
OUTER_FOLDS, INNER_FOLDS = 5, 3
TUNING_ROWS = 6_000                 # larger training sets are tuned on this many rows, then refitted on all
SELECTED_FEATURES = 20              # used by the leak-select fault only
FAULTS = ("none", "leak-speaker", "leak-select", "leak-scaler")


@dataclass(frozen=True)
class Job:
    task: str
    protocol: str
    model: str
    fold: int
    speakers: str = "adults"
    features: str = "sound"
    fault: str = "none"
    select: bool = False
    seed: int = SEED

    @property
    def regress(self) -> bool:
        return self.task == "fluency"


def outer_folds(table: tables.Table, task: str, protocol: str, seed: int = SEED) -> splits.Folds:
    if task == "commands":
        return [(np.flatnonzero(table.group == "train"), np.flatnonzero(table.group == "official"))]
    if protocol == "official":
        return splits.official(table.extra["official"])
    if protocol in ("speaker-out", "official folds", "loso"):
        return splits.leave_one_out(table.group)
    held_out = splits.by_group(table.group, OUTER_FOLDS, seed)
    if protocol == "speaker":
        return held_out
    if protocol == "random":
        return splits.at_random(len(table.y), OUTER_FOLDS, seed, [len(test) for _, test in held_out])
    raise ValueError(f"no protocol {protocol!r} for {task}")


def inner_folds(table: tables.Table, job: Job, train: np.ndarray) -> splits.Folds:
    """Folds of positions inside `train`. They follow the same rule as the outer split."""
    if job.task == "commands":
        raise ValueError("Speech Commands is tuned on its official validation list")
    if job.protocol == "random" or (job.task, job.protocol) == ("fsdd", "official"):
        return splits.at_random(len(train), INNER_FOLDS, job.seed)
    return splits.by_group(table.group[train], INNER_FOLDS, job.seed)


def quality(job: Job, truth: np.ndarray, guess: np.ndarray) -> float:
    """Higher is better: minus the squared error, or accuracy."""
    return -float(np.mean((truth - guess) ** 2)) if job.regress else float(np.mean(truth == guess))


# [S10] choose settings with training rows only
def tune(job: Job, table: tables.Table, train: np.ndarray) -> tuple[dict, float]:
    """The best settings and their inner score. The inner score never sees a test clip."""
    options = zoo.settings(job.model, job.regress)
    if job.task == "commands":
        some = np.random.default_rng(job.seed).permutation(train)[:TUNING_ROWS]
        pairs = [(some, np.flatnonzero(table.group == "val"))]
    else:
        pairs = [(train[a], train[b]) for a, b in inner_folds(table, job, train)]
    scores = [np.mean([quality(job, table.y[b], zoo.make(job.model, p, job.regress).fit(table.x[a], table.y[a])
                               .predict(table.x[b])) for a, b in pairs]) for p in options]
    best = int(np.argmax(scores))
    return options[best], float(scores[best])


def strongest_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.argsort(-np.nan_to_num(f_regression(x, y)[0]), kind="stable")[:SELECTED_FEATURES]


def prepare(job: Job, table: tables.Table, train: np.ndarray) -> None:
    """Optional feature selection, done right or wrong, and the leaking scaler."""
    if job.select or job.fault == "leak-select":
        rows = np.arange(len(table.y)) if job.fault == "leak-select" else train
        table.x = table.x[:, strongest_columns(table.x[rows], table.y[rows])]
    if job.fault == "leak-scaler":
        table.x = (table.x - table.x.mean(axis=0)) / np.maximum(table.x.std(axis=0), 1e-9)


# [S9] one outer fold: tune, refit, predict once
def run_fold(job: Job) -> dict:
    table = tables.load(job.task, job.speakers, job.features)
    protocol = "random" if job.fault == "leak-speaker" else job.protocol
    train, test = outer_folds(table, job.task, protocol, job.seed)[job.fold]
    if job.model == zoo.CHEAT:
        guess = zoo.SpeakerLookup().fit(table.group[train], table.y[train]).predict(table.group[test])
        return {"test": test, "guess": guess, "params": {}, "inner": float("nan")}
    prepare(job, table, train)
    params, inner = tune(job, table, train)
    model = zoo.make(job.model, params, job.regress).fit(table.x[train], table.y[train])
    return {"test": test, "guess": model.predict(table.x[test]), "params": params, "inner": inner}


def summarise(job: Job, table: tables.Table, parts: list[dict]) -> dict:
    test, guess = np.concatenate([p["test"] for p in parts]), np.concatenate([p["guess"] for p in parts])
    truth = table.y[test]
    if job.regress:
        out = metrics.scoring(truth, guess) | {"bands": metrics.within_one_by_band(truth, guess)}
        r = metrics.speaker_bootstrap(table.group[test], lambda rows: metrics.correlation(truth[rows], guess[rows]))
        w = metrics.speaker_bootstrap(table.group[test], lambda rows: metrics.within_one(truth[rows], guess[rows]))
        out |= {"r_interval": r, "within_one_interval": w}
        out["r_between"], out["r_within"] = metrics.between_and_within(truth, guess, table.group[test])
        if all(np.ptp(p["guess"]) < 1e-9 for p in parts):       # one constant per fold orders nothing
            out |= {"r": float("nan"), "r_interval": (float("nan"),) * 2, "r_between": float("nan"), "r_within": float("nan")}
    else:
        out = metrics.classification(truth, guess, int(table.y.max()) + 1)
        out["per_fold"] = [float(np.mean(table.y[p["test"]] == p["guess"])) for p in parts]
    return out | {"n_test": len(test), "params": [p["params"] for p in parts],
                  "inner_score": float(np.mean([p["inner"] for p in parts]))}


def evaluate(task: str, protocols: list[str], models: list[str], workers: int = 6, **options) -> dict:
    """{protocol: {model: summary}}. Predictions are kept in data/, for plots and the demo."""
    table = tables.load(task, options.get("speakers", "adults"), options.get("features", "sound"))
    jobs = [Job(task, p, m, f, **options) for p in protocols for m in models
            for f in range(len(outer_folds(table, task, p)))]
    parts, out = run_jobs(run_fold, [(j,) for j in jobs], workers), {p: {} for p in protocols}
    for protocol in protocols:
        for model in models:
            mine = [r for j, r in zip(jobs, parts) if (j.protocol, j.model) == (protocol, model)]
            job = next(j for j in jobs if (j.protocol, j.model) == (protocol, model))
            out[protocol][model] = summarise(job, table, mine)
            np.savez(prediction_path(job), test=np.concatenate([r["test"] for r in mine]),
                     guess=np.concatenate([r["guess"] for r in mine]))
    return out


def prediction_path(job: Job):
    tag = "_".join(str(v) for k, v in asdict(job).items() if k not in ("fold", "seed")).replace(" ", "-")
    return work_path(f"predictions/{tag}.npz")


def load_predictions(job: Job) -> tuple[np.ndarray, np.ndarray]:
    path = prediction_path(job)
    if not path.exists():
        raise FileNotFoundError(f"no saved predictions for {job.model} on {job.task} ({job.protocol}); run `train` first")
    saved = np.load(path)
    return saved["test"], saved["guess"]


# [S9] the leak in one number: same clips, same sizes, only the split differs
def leak_gap(model: str, features: str = "sound", speakers: str = "adults") -> dict:
    table, order = tables.load("fluency", speakers, features), {}
    for protocol in ("random", "speaker"):
        test, guess = load_predictions(Job("fluency", protocol, model, 0, speakers, features))
        order[protocol] = guess[np.argsort(test)]
    a, b, y = order["random"], order["speaker"], table.y
    out = {}
    for name, score in (("r", metrics.correlation), ("within_one", metrics.within_one)):
        interval = metrics.speaker_bootstrap(table.group, lambda rows: score(y[rows], a[rows]) - score(y[rows], b[rows]))
        out[name] = {"gap": score(y, a) - score(y, b), "interval": interval}
    return out


def chosen_model(results: dict) -> str:
    """The real model with the best inner score. Test clips play no part in the choice."""
    real = {m: r["inner_score"] for m, r in results.items()
            if m not in ("dummy", "always 8", "always the mean", zoo.CHEAT)}
    return max(real, key=real.get)


def save_results(name: str, results: dict) -> None:
    """Merge into outputs/results.json, sorted, so a rerun of one part leaves the rest alone."""
    path = OUTPUT_DIR / "results.json"
    every = json.loads(path.read_text()) if path.exists() else {}
    every[name] = results
    path.write_text(json.dumps(without_nan(every), indent=1, sort_keys=True) + "\n")


def without_nan(value):
    """JSON has no nan, so an undefined number becomes null."""
    if isinstance(value, dict):
        return {str(k): without_nan(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [without_nan(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value.item() if isinstance(value, np.generic) else value


def read_results() -> dict:
    path = OUTPUT_DIR / "results.json"
    if not path.exists():
        raise FileNotFoundError("no results yet; run ./vl -m p06_baselines reproduce")
    return json.loads(path.read_text())

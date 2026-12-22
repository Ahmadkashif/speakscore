"""The run list: what was changed, one thing at a time, and what it did.

What it is: 23 runs, the base run included, the learning-rate range
test, the start-up checks and the run log.
Why it exists in a voice agent: "we use AdamW" is a habit. "AdamW beat SGD by
this much on our data" is a reason.
Deck slides: "Loss before training", "Twenty runs", "The bug diary".
"""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import torch

from p06_baselines import OUTPUT_DIR
from p06_baselines.mlp import look_inside
from p06_baselines.pool import run_jobs
from p06_baselines.trainer import (TrainConfig, Pictures, best_model, folder, load_pictures, make_model, make_optimizer,
                                   train)

BASE = TrainConfig()
RUN_LOG = OUTPUT_DIR / "runs.jsonl"
OVERFIT_CLIPS, OVERFIT_STEPS = 32, 300
RANGE_STEPS, RANGE_SMOOTH = 150, 0.9

# [S22] one change per row. SGD gets its own rate, and a decay that shrinks weights as fast as the base run does
RUNS: dict[str, TrainConfig] = {
    "base": BASE,
    "optimizer sgd": BASE.with_(optimizer="sgd", lr=0.1, weight_decay=1e-4),
    "optimizer momentum": BASE.with_(optimizer="momentum", lr=0.03, weight_decay=3e-4),
    "lr 0.0001": BASE.with_(lr=1e-4),
    "lr 0.0003": BASE.with_(lr=3e-4),
    "lr 0.003": BASE.with_(lr=3e-3),
    "lr 0.01": BASE.with_(lr=1e-2),
    "init bad": BASE.with_(init="bad"),
    "norm none": BASE.with_(norm="none"),
    "norm none, init bad": BASE.with_(norm="none", init="bad"),
    "norm layer": BASE.with_(norm="layer"),
    "dropout 0": BASE.with_(dropout=0.0),
    "dropout 0.5": BASE.with_(dropout=0.5),
    "weight decay 0": BASE.with_(weight_decay=0.0),
    "weight decay 0.1": BASE.with_(weight_decay=0.1),
    "schedule none": BASE.with_(schedule="none"),
    "schedule warmup": BASE.with_(schedule="warmup-cosine"),
    "seed 7": BASE.with_(seed=7),                 # how large is luck?
    "seed 8": BASE.with_(seed=8),
    "zero input": BASE.with_(zero_input=True),
    "bug: no zero_grad": BASE.with_(bug="no-zero-grad"),
    "bug: BatchNorm in train mode": BASE.with_(bug="bn-train-mode"),
    "bug: shuffled labels": BASE.with_(bug="shuffled-labels"),
}
NOT_A_CANDIDATE = ("seed", "zero input", "bug")


def run_one(config: TrainConfig, fresh: bool = False) -> dict:
    """Train, or read the finished run with the same config."""
    done = folder(config) / "result.json"
    if done.exists() and not fresh:
        return json.loads(done.read_text())
    for name in ("result.json", "paused.pt", "best.pt"):
        (done.parent / name).unlink(missing_ok=True)
    result = train(config)
    done.write_text(json.dumps(result))
    return result


def run_many(names: list[str], workers: int, fresh: bool = False) -> dict[str, dict]:
    load_pictures("train")                                 # write the scaler once, before the processes start
    return dict(zip(names, run_jobs(run_one, [(RUNS[n], fresh) for n in names], workers)))


def best_row(result: dict) -> dict:
    return result["history"][result["best_epoch"] - 1]


# [S22] every run leaves its config, seed, versions and numbers
def write_log(results: dict[str, dict]) -> None:
    versions = {"torch": torch.__version__, "numpy": np.__version__}
    lines = [json.dumps({"id": RUNS[n].run_id, "name": n, "config": asdict(RUNS[n]), "versions": versions,
                         "first_loss": r["first_loss"], "best_epoch": r["best_epoch"], "history": r["history"]},
                        sort_keys=True) for n, r in results.items()]
    RUN_LOG.write_text("\n".join(lines) + "\n")


def read_log() -> list[dict]:
    if not RUN_LOG.exists():
        raise FileNotFoundError("no run log yet; run ./vl -m p06_baselines ablate")
    return [json.loads(line) for line in RUN_LOG.read_text().splitlines()]


def candidate(name: str) -> bool:
    return not name.startswith(NOT_A_CANDIDATE)


def winner(results: dict[str, dict]) -> str:
    """The best validation accuracy at each run's best epoch. The test set is not read."""
    return max((n for n in results if candidate(n)), key=lambda n: best_row(results[n])["val_accuracy"])


# [S17] can it memorize 32 clips? If not, the loop is broken
def overfit(config: TrainConfig = BASE, data: Pictures | None = None, steps: int = OVERFIT_STEPS) -> list[float]:
    data, config = data or load_pictures("train"), config.with_(dropout=0.0, weight_decay=0.0)
    rows = np.sort(np.random.default_rng(config.seed).permutation(len(data.y))[:OVERFIT_CLIPS])
    x, y, model = data.batch(rows), data.y[rows], make_model(config)
    optimizer, losses = make_optimizer(config, model), []
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


# [S21] raise the rate a little every step and watch where the loss falls fastest
def lr_range(optimizer: str, low: float, high: float, data: Pictures | None = None) -> dict:
    data, config = data or load_pictures("train"), BASE.with_(optimizer=optimizer)
    model, order = make_model(config), np.random.default_rng(config.seed).permutation(len(data.y))
    opt, rates, smooth, average = make_optimizer(config, model), np.geomspace(low, high, RANGE_STEPS), [], 0.0
    for step, lr in enumerate(rates):
        rows = np.sort(order[step * config.batch % (len(order) - config.batch):][:config.batch])
        for group in opt.param_groups:
            group["lr"] = float(lr)
        loss = torch.nn.functional.cross_entropy(model(data.batch(rows)), data.y[rows])
        opt.zero_grad()
        loss.backward()
        opt.step()
        average = RANGE_SMOOTH * average + (1 - RANGE_SMOOTH) * loss.item()
        smooth.append(average / (1 - RANGE_SMOOTH ** (step + 1)))
        if smooth[-1] > 4 * min(smooth):
            break
    rates = rates[:len(smooth)]
    return {"optimizer": optimizer, "rates": rates.tolist(), "loss": smooth, "lowest_at": float(rates[int(np.argmin(smooth))])}


def inside(names: tuple[str, ...], data: Pictures | None = None) -> dict:
    """Activations and gradients of untrained networks on one batch."""
    data = data or load_pictures("train")
    rows = np.sort(np.random.default_rng(BASE.seed).permutation(len(data.y))[:256])
    return {n: look_inside(make_model(RUNS[n]).train(), data.batch(rows), data.y[rows]) for n in names}


def official_predictions(name: str) -> tuple[np.ndarray, np.ndarray]:
    data, model = load_pictures("official"), best_model(RUNS[name])
    with torch.no_grad():
        guess = torch.cat([model(data.batch(np.arange(i, min(i + 512, len(data.y)))
                                            , RUNS[name].zero_input)).argmax(1) for i in range(0, len(data.y), 512)])
    return data.y.numpy(), guess.numpy()

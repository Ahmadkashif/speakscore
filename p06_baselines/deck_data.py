"""Numbers and up to four credited adult clips for the study deck.

What it is: reads outputs/ and writes deck_data.js, plus audio, into the folder
given with --to. Nothing is written into this repo.
Why it exists: the deck's charts must show stored results, not typed ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from p01_phoneline.io import load_audio, write_wav
from p06_baselines import ablate, bakeoff, fluency, metrics, tables
from p06_baselines.data.speechocean import CREDIT, load
from p06_baselines.demo import SHOWN, describe, pick_clips
from p06_baselines.neighbours import Scorer
from p06_baselines.run_score import chosen

PEAK = 0.8                  # every clip is played at the same peak level


def tidy(value, digits: int = 4):
    if isinstance(value, dict):
        return {k: tidy(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [tidy(v, digits) for v in value]
    return round(float(value), digits) if isinstance(value, (float, np.floating)) else value


def deck_clips() -> dict[str, dict]:
    """The demo's answer, its two nearest neighbours, and the demo's miss."""
    name, params = chosen()
    clips, timing = load("adults"), tables.load("fluency", features="timing")
    test, guess = bakeoff.load_predictions(bakeoff.Job("fluency", "speaker", name, 0))
    middle, miss = pick_clips(clips.truth[test], guess)
    row = int(test[middle])
    near = Scorer(name, params, leave_out=(str(clips.speaker[row]),)).nearest(timing.x[row], 2)
    picks = {"answer": (row, guess[middle]), "neighbour1": (near[0].row, None), "neighbour2": (near[1].row, None),
             "miss": (int(test[miss]), guess[miss])}
    return {k: {"row": r, "text": clips.texts[r].lower(), "experts": int(clips.truth[r]),
                "model": None if g is None else float(g), "features": dict(zip(SHOWN, describe(timing, r)))}
            for k, (r, g) in picks.items()}


def run_deck_data(args) -> None:
    results, clips, picks = bakeoff.read_results(), load("adults"), deck_clips()
    out_dir = Path(args.to)
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    for key, pick in picks.items():
        x, rate = load_audio(clips.paths[pick.pop("row")])
        write_wav(out_dir / "audio" / f"{key}.wav", x * PEAK / np.abs(x).max(), rate)
        if key == "answer":
            pick["level"] = fluency.level_db(x.astype(np.float64))
    name, _ = chosen(results)
    test, guess = bakeoff.load_predictions(bakeoff.Job("fluency", "speaker", name, 0))
    grid = np.zeros((11, 11), dtype=int)
    np.add.at(grid, (clips.truth[test].astype(int), metrics.whole_score(guess).astype(int)), 1)
    log = {r["name"]: r["history"] for r in ablate.read_log()}
    data = {"credit": CREDIT, "clips": picks, "counts": results["labels"]["counts"], "model": name, "grid": grid.tolist(),
            "fluency": {p: {m: {k: r[k] for k in ("r", "within_one", "band_average")} for m, r in scores.items()}
                        for p, scores in results["fluency"].items()},
            "learning_curve": results["learning_curve"]["points"], "c_curve": results["c_curve"]["points"],
            "nine": results["nine"], "pca": {k: results["unsupervised"][k] for k in ("flat", "digit", "speaker")},
            "makemore": {k: v["curve"] for k, v in results["makemore_names"].items()}, "lr_range": results["lr_range"],
            "runs": {n: {k: [r[k] for r in h] for k in ("train_loss", "val_loss", "val_accuracy")} for n, h in log.items()}}
    (out_dir / "deck_data.js").write_text("window.P06 = " + json.dumps(tidy(data), separators=(",", ":")) + ";\n")
    print(f"wrote deck_data.js and {len(picks)} clips. Credit: {CREDIT}")

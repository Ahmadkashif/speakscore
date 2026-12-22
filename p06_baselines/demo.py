"""The live demo: hear an answer, see its score, hear the clips behind the score.

What it is: eight steps on held-out adult speakers. Clips stay in data/.
Why it exists: a table of correlations convinces nobody who teaches speaking.
"""
from __future__ import annotations

import time

import numpy as np

from p01_phoneline.io import load_audio
from p01_phoneline.player import play
from p02_features.console import heading, kv, print_table
from p06_baselines import bakeoff, metrics, tables, zoo
from p06_baselines.data.speechocean import CREDIT, load
from p06_baselines.neighbours import Scorer
from p06_baselines.run_score import MODELS, chosen

PAUSE_S = 2.0
SHOWN = ("syllables per s", "pause share", "pauses", "longest pause s", "pitch spread semitones")


def play_clip(clips, row: int) -> None:
    play(clips.paths[row])


class Stage:
    def __init__(self, args) -> None:
        self.args, self.number = args, 0

    def step(self, title: str) -> None:
        if self.number and not self.args.no_pause:
            time.sleep(PAUSE_S)
        self.number += 1
        heading(f"{self.number}. {title}")

    def hear(self, clips, row: int, label: str) -> None:
        print(f"{'playing' if not self.args.no_play else 'would play'}: {label}, \"{clips.texts[row].lower()}\"")
        if not self.args.no_play:
            play_clip(clips, row)


def pick_clips(truth: np.ndarray, guess: np.ndarray) -> tuple[int, int]:
    """Positions of the clip with the middle error, and of the 20th largest error."""
    order = np.argsort(np.abs(guess - truth), kind="stable")
    return int(order[len(order) // 2]), int(order[-20])


def describe(timing: tables.Table, row: int) -> list[float]:
    return [float(timing.x[row, timing.names.index(n)]) for n in SHOWN]


# [S2] one answer, from sound to score to reasons
def run_demo(args) -> None:
    results, stage = bakeoff.read_results(), Stage(args)
    name, params = chosen(results)
    clips, timing = load("adults"), tables.load("fluency", features="timing")
    test, guess = bakeoff.load_predictions(bakeoff.Job("fluency", "speaker", name, 0))
    truth = clips.truth[test]
    middle, miss = pick_clips(truth, guess)
    middle = args.clip % len(test) if args.clip is not None else middle

    stage.step("The student's problem")
    print("Was that answer fluent? The teacher has 30 students and no time today.")
    print("This model gives the 0 to 10 fluency score that five experts would give. It is not an IELTS band.")

    stage.step("An answer from a speaker the model has never heard")
    row = int(test[middle])
    stage.hear(clips, row, "the answer")
    print_table(list(SHOWN), [describe(timing, row)])

    stage.step("The score")
    scorer = Scorer(name, params, leave_out=(str(clips.speaker[row]),))
    score = scorer.score(scorer.sound.x[row])
    kv("model, trained without this speaker", f"{score:.1f}")
    kv("experts' median", int(clips.truth[row]))

    stage.step("Why that score: the nearest scored training answers, by rate, pauses and melody")
    near = scorer.nearest(timing.x[row], args.neighbours)
    print_table(["neighbour", "experts' score", "distance", *SHOWN],
                [(i + 1, int(n.score), f"{n.distance:.2f}", *describe(timing, n.row)) for i, n in enumerate(near)])
    for i, n in enumerate(near):
        stage.hear(clips, n.row, f"neighbour {i + 1}, experts gave {int(n.score)}")

    stage.step("A miss")
    row = int(test[miss])
    stage.hear(clips, row, f"experts gave {int(truth[miss])}, the model says {guess[miss]:.1f}")
    print_table(list(SHOWN), [describe(timing, row)])

    stage.step("The flattering number")
    f = results["fluency"]
    print_table(["split", "correlation", "within 1 point %"],
                [(label, f"{f[p][name]['r']:.3f}", 100 * f[p][name]["within_one"])
                 for p, label in (("random", "random, speakers shared"), ("speaker", "new speakers"))])

    stage.step("The cheat that never listens")
    cheat = f["random"][zoo.CHEAT]
    print("Answer with the speaker's average score from training. No audio is used.")
    kv("correlation, random split", f"{cheat['r']:.3f}")
    kv("correlation, new speakers", "none: it has never met them")

    stage.step("The whole table, new speakers")
    one = results["labels"]["one_expert"]
    rows = [(m, "-" if r["r"] is None else f"{r['r']:.3f}", 100 * r["within_one"], 100 * r["band_average"])
            for m, r in ((m, f["speaker"][m]) for m in MODELS)]
    print_table(["model", "correlation", "within 1 point %", "same, bands equal %"],
                rows + [("one expert against four", f"{one['r']:.3f}", 100 * one["within_one"], "-")])
    print(f"\nClips: {CREDIT}. Adult speakers only.")


def run_predict(args) -> None:
    from p01_phoneline.resample import resample_to
    from p06_baselines.features import CONFIGS, clip_vector
    from p06_baselines.neighbours import vectors_for

    x, rate = load_audio(args.wav)
    x = x.astype(np.float64)
    need = CONFIGS["fsdd" if args.task == "fsdd" else "speech"].sr
    if args.inject != "wrong-rate" and rate != need:
        x = resample_to(x, rate, need)
    heading(f"{args.task}: {args.wav.rsplit('/', 1)[-1]}")
    if args.task == "fsdd":
        table = tables.load("fsdd")
        train = table.extra["official"] == "train"
        model = zoo.make("logistic L2", {"C": 0.1}).fit(table.x[train], table.y[train])
        p = model.predict_proba(clip_vector(x, CONFIGS["fsdd"]).astype(np.float64)[None])[0]
        kv("digit", int(p.argmax()))
        print_table(["digit", "probability %"], [(int(i), 100 * p[i]) for i in np.argsort(-p)[:3]])
        return
    scorer = Scorer(*chosen())
    sound, timing = vectors_for(x)
    kv("fluency, 0 to 10 (not an IELTS band)", f"{metrics.SCORE_MIN + scorer.score(sound):.1f}")
    print_table(["neighbour", "experts' score", "distance"],
                [(i + 1, int(n.score), f"{n.distance:.2f}") for i, n in enumerate(scorer.nearest(timing, args.neighbours))])

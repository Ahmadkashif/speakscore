"""One command that reruns every quoted number and compares it with the stored one.

What it is: a list of stages, each a set of ordinary commands. A stage saves
its printed text. Afterwards the text and outputs/results.json must equal the
earlier ones exactly.
Why it exists: a number nobody can produce twice is a rumour. The promise holds
on one machine with the same package versions, not on every CPU.
Deck slide: "Same command, same bits".
"""
from __future__ import annotations

import contextlib
import json
import shutil
import sys

from p06_baselines import OUTPUT_DIR, WORK_DIR
from p06_baselines.pool import Clock

STAGES: dict[str, list[list[str]]] = {
    "labels": [["labels"]],
    "digits": [["train", "--config", "fsdd.yaml"], ["confusion", "--task", "fsdd"]],
    "sounds": [["train", "--config", "esc50.yaml"], ["confusion", "--task", "esc50"]],
    "fluency": [["fluency", "--protocol", "random", "speaker", "official", "--save", "fluency"], ["gap"]],
    "fluency_loso": [["fluency", "--protocol", "loso", "--model", "ridge", "SVR", "--save", "fluency_loso"]],
    "fluency_features": [["fluency", "--protocol", "random", "speaker", "--features", f, "--model", "ridge", "SVR", "random forest",
                          "--save", f"fluency_{f}"] for f in ("length", "timing", "mfcc", "sound+text")],
    "fluency_study": [["curve"], ["errors"], ["speaker-id"]],
    "faults": [["fluency", "--protocol", "speaker", "--model", "ridge", "--select", "--save", "select_right"],
               ["fluency", "--protocol", "speaker", "--model", "ridge", "--inject", "leak-select", "--save", "leak_select"],
               ["fluency", "--protocol", "speaker", "--model", "ridge", "--inject", "leak-scaler", "--save", "leak_scaler"],
               ["fluency", "--protocol", "speaker", "--model", "ridge", "--inject", "leak-speaker", "--save", "leak_speaker"]],
    "digits_study": [["unsup"], ["c-curve"], ["nine"], ["wrong-rate"]],
    "findings": [["findings"]],
    "ninja": [["ninja"], ["ninja", "--dtype", "float32"]],
    "makemore": [["makemore"], ["makemore", "--corpus", "words", "--stage", "batchnorm"]],
    "commands": [["train", "--config", "commands.yaml"]],
    "sanity": [["sanity"], ["lr-range"]],
    "ablate": [["ablate"]],
    "mlp_test": [["mlp-test"], ["runs"]],
    "demo": [["demo", "--no-play", "--no-pause"]],
}
TRAINED = {"makemore": "makemore", "ablate": "runs"}     # stage: its folder in data/p06_baselines, deleted by --from-scratch


class Tee:
    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> None:
        for stream in self.streams:
            stream.write(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def snapshot(stage: str) -> dict[str, str]:
    """The stored text of a stage and the stored results, as strings."""
    log, results = OUTPUT_DIR / f"log_{stage}.txt", OUTPUT_DIR / "results.json"
    return {"text": log.read_text() if log.exists() else "", "results": results.read_text() if results.exists() else "{}"}


def differences(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """What changed. New entries count as new, not as different."""
    old, new = json.loads(before["results"]), json.loads(after["results"])
    changed = [f"results.json: {key}" for key in old if old[key] != new.get(key)]
    return changed + (["printed text"] if before["text"] and before["text"] != after["text"] else [])


# [S25] run, save, compare
def run_stage(stage: str, main, jobs: int) -> list[str]:
    before = snapshot(stage)
    with open(OUTPUT_DIR / f"log_{stage}.txt", "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        for argv in STAGES[stage]:
            print("$ ./vl -m p06_baselines " + " ".join(argv))
            if main([*argv, "--jobs", str(jobs)]) != 0:
                raise RuntimeError(f"stage {stage} failed at: {' '.join(argv)}")
            print()
    return differences(before, snapshot(stage)) if before["text"] else ["first run, nothing to compare"]


def run_reproduce(args) -> int:
    from p06_baselines.__main__ import main

    if args.from_scratch:
        for stage in set(args.only or STAGES) & set(TRAINED):
            shutil.rmtree(WORK_DIR / TRAINED[stage], ignore_errors=True)
    verdicts = {}
    for stage in args.only or STAGES:
        clock = Clock()
        verdicts[stage] = run_stage(stage, main, args.jobs)
        print(f"[{stage}] {clock}: {'identical' if not verdicts[stage] else '; '.join(verdicts[stage])}", file=sys.stderr, flush=True)
    different = {s: v for s, v in verdicts.items() if v and "first run" not in v[0]}
    print(f"\n{len(verdicts) - len(different)} of {len(verdicts)} stages without a difference", file=sys.stderr)
    return 1 if different else 0

"""Command line for every experiment: ./vl -m p06_baselines <subcommand> --help

What it is: argparse wiring only. Handlers live in run_score, run_bakeoff,
run_neural, demo and reproduce, and are imported when needed.
"""
from __future__ import annotations

import argparse
import sys

from p06_baselines import OUTPUT_DIR
from p06_baselines.data.speechocean import SPEAKER_SETS

TASKS = ("fsdd", "esc50", "fluency", "commands")


def add_score(sub) -> None:
    p = sub.add_parser("download", help="speechocean762, chosen speakers only")
    p.add_argument("--speakers", choices=SPEAKER_SETS, default="adults")
    p = sub.add_parser("cache", help="compute the feature tables")
    p.add_argument("--task", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--speakers", choices=SPEAKER_SETS, default="adults")
    p = sub.add_parser("labels", help="what the experts' scores say before any sound is heard")
    p.add_argument("--speakers", choices=SPEAKER_SETS, default="adults")
    p = sub.add_parser("fluency", help="predict the fluency score")
    p.add_argument("--protocol", nargs="+", choices=("random", "speaker", "loso", "official"), default=["random", "speaker"])
    p.add_argument("--features", choices=("length", "timing", "mfcc", "sound", "sound+text"), default="sound")
    p.add_argument("--model", nargs="+")
    p.add_argument("--select", action="store_true", help="keep the 20 strongest features, chosen on training rows")
    p.add_argument("--inject", choices=("none", "leak-speaker", "leak-select", "leak-scaler"), default="none")
    p.add_argument("--speakers", choices=SPEAKER_SETS, default="adults")
    p.add_argument("--save", default="", metavar="NAME")
    sub.add_parser("gap", help="random split minus speakers held out")
    p = sub.add_parser("curve", help="learning curve over training speakers")
    p.add_argument("--counts", nargs="+", type=int)
    p = sub.add_parser("errors", help="the largest fluency misses")
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--play", action="store_true")


def add_bakeoff(sub) -> None:
    p = sub.add_parser("train", help="classical models from a config file")
    p.add_argument("--config", default="fsdd.yaml")
    p.add_argument("--protocol", nargs="+")
    p.add_argument("--model", nargs="+")
    p.add_argument("--seed", type=int)
    p = sub.add_parser("confusion", help="weak classes and mix-ups")
    p.add_argument("--task", choices=("fsdd", "esc50", "commands"), default="fsdd")
    p.add_argument("--protocol")
    p.add_argument("--model")
    sub.add_parser("unsup", help="PCA and k-means on digits")
    sub.add_parser("speaker-id", help="name the speaker from the same features")
    p = sub.add_parser("c-curve", help="C of the RBF SVM on digits")
    p.add_argument("--gamma", type=float, default=0.003)
    sub.add_parser("findings", help="three errors traced back to measured features")
    sub.add_parser("wrong-rate", help="digits saved at 16 kHz and read as 8 kHz")
    sub.add_parser("nine", help="ROC and PR for nine against the rest")
    p = sub.add_parser("predict", help="label or score a WAV")
    p.add_argument("wav")
    p.add_argument("--task", choices=("fsdd", "fluency"), default="fluency")
    p.add_argument("--neighbours", type=int, default=3)
    p.add_argument("--inject", choices=("none", "wrong-rate"), default="none")


def add_neural(sub) -> None:
    p = sub.add_parser("makemore", help="the letter model and its four fixes")
    p.add_argument("--corpus", choices=("names", "words"), default="names")
    p.add_argument("--stage", nargs="+", choices=("original", "softmax", "tanh", "kaiming", "batchnorm"),
                   default=["original", "softmax", "tanh", "kaiming", "batchnorm"])
    p.add_argument("--steps", type=int, default=200_000)
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--fresh", action="store_true", help="train again")
    p = sub.add_parser("ninja", help="gradients by hand against autograd")
    p.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    p.add_argument("--batch", type=int, default=32)
    sub.add_parser("sanity", help="first loss, memorizing 32 clips, a look inside")
    p = sub.add_parser("lr-range", help="learning-rate range test")
    p.add_argument("--optimizer", nargs="+", choices=("sgd", "momentum", "adamw"), default=["sgd", "momentum", "adamw"])
    p.add_argument("--low", type=float, default=1e-5)
    p.add_argument("--high", type=float, default=10.0)
    p = sub.add_parser("mlp", help="one training run")
    p.add_argument("--optimizer", choices=("sgd", "momentum", "adamw"), default="adamw")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--schedule", choices=("none", "cosine", "warmup-cosine"), default="cosine")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--init", choices=("kaiming", "bad"), default="kaiming")
    p.add_argument("--norm", choices=("none", "batch", "layer"), default="batch")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=0)
    p.add_argument("--zero-input", action="store_true")
    p.add_argument("--inject", dest="bug", choices=("none", "no-zero-grad", "bn-train-mode", "shuffled-labels"), default="none")
    p.add_argument("--stop-after", type=int, help="pause after this epoch; run again to resume")
    p.add_argument("--seed", type=int, default=6)
    p = sub.add_parser("ablate", help="the whole run list")
    p.add_argument("--only", nargs="+", metavar="PREFIX")
    p.add_argument("--fresh", action="store_true", help="train again")
    sub.add_parser("mlp-test", help="the one look at the official test set")
    p = sub.add_parser("runs", help="the run log")
    p.add_argument("--rerun", metavar="ID", help="train a logged run again and compare")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./vl -m p06_baselines", description="Speakscore: baselines and training discipline")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="the live demo")
    p.add_argument("--clip", type=int, help="another held-out clip, by position")
    p.add_argument("--neighbours", type=int, default=3)
    p.add_argument("--no-play", action="store_true")
    p.add_argument("--no-pause", action="store_true")
    add_score(sub)
    add_bakeoff(sub)
    add_neural(sub)
    p = sub.add_parser("reproduce", help="rerun every quoted number and compare bit for bit")
    p.add_argument("--only", nargs="+", metavar="STAGE")
    p.add_argument("--from-scratch", action="store_true", help="also train the networks again")
    p = sub.add_parser("deck-data", help="write the numbers and clips the deck uses, outside this repo")
    p.add_argument("--to", required=True, metavar="FOLDER")
    for name, p in sub.choices.items():
        p.add_argument("--jobs", type=int, default=6, help="processes, one thread each; the result does not change")
    return parser


def handler_for(command: str):
    from p06_baselines import demo, reproduce, run_bakeoff, run_neural, run_score

    if command == "deck-data":
        from p06_baselines.deck_data import run_deck_data
        return run_deck_data
    name = f"run_{command.replace('-', '_')}"
    return next(getattr(m, name) for m in (demo, reproduce, run_score, run_bakeoff, run_neural) if hasattr(m, name))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    from p06_baselines.pool import one_thread

    one_thread()                     # everywhere, so that a number never depends on how a command was started
    try:
        return handler_for(args.command)(args) or 0
    except (FileNotFoundError, ValueError) as error:
        print(f"cannot run: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

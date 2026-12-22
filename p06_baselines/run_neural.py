"""Commands about training networks: makemore, manual gradients, the MLP and its runs."""
from __future__ import annotations

import json

import numpy as np

from p02_features.console import heading, kv, print_table
from p06_baselines import ablate, bakeoff, makemore, metrics, ninja, plots
from p06_baselines.mlp import CLASSES, FIRST_LOSS
from p06_baselines.pool import run_jobs, work_path
from p06_baselines.trainer import TrainConfig


def makemore_job(stage: str, corpus: str, steps: int, fresh: bool) -> dict:
    path = work_path(f"makemore/{corpus}_{stage}_{steps}.json")
    if fresh or not path.exists():
        net, out = makemore.train(stage, corpus, steps)
        path.write_text(json.dumps(out | {"samples": makemore.sample(net, 20)}))
    return json.loads(path.read_text())


def run_makemore(args) -> None:
    rows, out = run_jobs(makemore_job, [(s, args.corpus, args.steps, args.fresh) for s in args.stage], args.jobs), {}
    heading(f"makemore on {args.corpus}, {args.steps} steps")
    lecture = makemore.LECTURE_DEV_LOSS if args.corpus == "names" else {}
    print_table(["version", "first loss", "saturated at start %", "train loss", "dev loss", "lecture's dev loss"],
                [(r["stage"], r["first_loss"], "-" if r["saturated_at_start"] is None else f"{100 * r['saturated_at_start']:.1f}",
                  f"{r['train']:.4f}", f"{r['dev']:.4f}", f"{lecture[r['stage']]:.4f}" if lecture else "-") for r in rows])
    print("\ninvented by the last version:", ", ".join(rows[-1]["samples"][:args.samples]))
    if args.steps == makemore.STEPS and len(args.stage) > 1 or args.corpus == "words":
        bakeoff.save_results(f"makemore_{args.corpus}", {r["stage"]: r for r in rows})


def run_ninja(args) -> None:
    gaps = ninja.compare(args.batch, args.dtype)
    heading(f"Gradients by hand against autograd, {args.dtype}, batch {args.batch}")
    print_table(["parameter", "largest absolute difference"], [(k, f"{v:.1e}") for k, v in gaps.items()])
    kv("largest of all", f"{max(gaps.values()):.1e}")
    bakeoff.save_results(f"ninja_{args.dtype}", gaps)


def run_sanity(args) -> None:
    from p06_baselines.pool import one_thread
    from p06_baselines.trainer import load_pictures, make_model, measure

    one_thread()
    val, out = load_pictures("val"), {"ln12": FIRST_LOSS}
    heading("Before training")
    kv("ln(12), the loss of knowing nothing", f"{FIRST_LOSS:.3f}")
    for name in ("base", "norm none, init bad"):
        config = ablate.RUNS[name]
        out[name] = measure(make_model(config), val, config)[0]
        kv(f"first loss, {name}", f"{out[name]:.3f}")
    losses = ablate.overfit()
    out["overfit"] = losses[::10] + [losses[-1]]
    heading(f"Memorizing {ablate.OVERFIT_CLIPS} clips")
    kv(f"loss after {ablate.OVERFIT_STEPS} steps", f"{losses[-1]:.5f}")
    kv("first step under 0.01", next(i + 1 for i, v in enumerate(losses) if v < 0.01))
    out["inside"] = ablate.inside(("norm none", "norm none, init bad", "base"))
    heading("Inside an untrained network, no normalization")
    print_table(["init", "layer", "activation spread", "silent %", "gradient spread"],
                [(n, r["layer"], f"{r['activation_spread']:.3g}", 100 * r["zeros"], f"{r['gradient_spread']:.1e}")
                 for n, rows in out["inside"].items() for r in rows])
    bakeoff.save_results("sanity", out)


def run_lr_range(args) -> None:
    from p06_baselines.pool import one_thread

    one_thread()
    out = {o: ablate.lr_range(o, args.low, args.high) for o in args.optimizer}
    heading("Learning-rate range test")
    print_table(["optimizer", "loss is lowest at", "a tenth of that"], [(o, f"{r['lowest_at']:.2g}", f"{r['lowest_at'] / 10:.2g}") for o, r in out.items()])
    plots.lr_ranges(out)
    bakeoff.save_results("lr_range", out)


# [S22] the table of runs
def run_ablate(args) -> None:
    names = [n for n in ablate.RUNS if not args.only or any(n.startswith(p) for p in args.only)]
    results = ablate.run_many(names, args.jobs, args.fresh)
    base = ablate.best_row(results["base"])["val_accuracy"] if "base" in results else None
    heading(f"{len(names)} runs, {ablate.BASE.epochs} epochs, validation clips")
    print_table(["run", "id", "first loss", "best epoch", "train loss", "val loss", "val accuracy %", "against base"],
                [(n, ablate.RUNS[n].run_id, r["first_loss"], r["best_epoch"], ablate.best_row(r)["train_loss"],
                  ablate.best_row(r)["val_loss"], 100 * ablate.best_row(r)["val_accuracy"],
                  f"{100 * (ablate.best_row(r)['val_accuracy'] - base):+.2f}" if base else "-") for n, r in results.items()])
    if not args.only:
        ablate.write_log(results)
        kv("best on validation", ablate.winner(results))
        plots.bug_diary(results)


def run_mlp_test(args) -> None:
    """The one look at the official test set: the winner, the zero-input run, and the classical models."""
    results = {n: ablate.run_one(ablate.RUNS[n]) for n in ablate.RUNS}
    name, out = ablate.winner(results), {}
    for run in (name, "zero input"):
        truth, guess = ablate.official_predictions(run)
        out[run] = metrics.classification(truth, guess, CLASSES)
    classical = bakeoff.read_results()["commands"]["official"]
    heading("12-class test set, 4,890 clips")
    print_table(["model", "accuracy %", "macro F1 %"],
                [(f"MLP ({n})" if n == name else "MLP (zero input)", 100 * r["accuracy"], 100 * r["macro_f1"]) for n, r in out.items()]
                + [(n, 100 * r["accuracy"], 100 * r["macro_f1"]) for n, r in classical.items()])
    bakeoff.save_results("mlp_test", {"winner": name, "winner_scores": out[name], "zero_input": out["zero input"]})


def run_mlp(args) -> None:
    from p06_baselines.pool import one_thread
    from p06_baselines.trainer import train

    one_thread()
    fields = TrainConfig.__dataclass_fields__
    config = TrainConfig(**{k: v for k, v in vars(args).items() if k in fields})
    state = train(config, args.stop_after)
    heading(f"Run {config.run_id}")
    print_table(["epoch", "train loss", "val loss", "val accuracy %", "gradient norm", "update ratio"],
                [(r["epoch"], r["train_loss"], r["val_loss"], 100 * r["val_accuracy"], r["gradient_norm"], f"{r['update_ratio']:.1e}")
                 for r in state["history"]])


def run_runs(args) -> None:
    log = ablate.read_log()
    if not args.rerun:
        print_table(["id", "name", "val accuracy %"], [(r["id"], r["name"], 100 * r["history"][r["best_epoch"] - 1]["val_accuracy"]) for r in log])
        return
    entry = next((r for r in log if r["id"] == args.rerun), None)
    if entry is None:
        raise ValueError(f"no run {args.rerun} in the log")
    again = run_jobs(ablate.run_one, [(TrainConfig(**entry["config"]), True)], 1)[0]
    kv("same history, bit for bit", json.loads(json.dumps(again["history"])) == entry["history"])

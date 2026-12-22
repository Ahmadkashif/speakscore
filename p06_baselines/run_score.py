"""Commands about the fluency score: download, train, the leak, the learning curve."""
from __future__ import annotations

import numpy as np

from p02_features.console import heading, kv, print_table
from p06_baselines import bakeoff, explore, fluency, metrics, tables, zoo
from p06_baselines.pool import run_jobs

MODELS = [*zoo.REGRESSORS, zoo.CHEAT]
LOSO_MODELS = ["ridge", "SVR"]
PROTOCOL_TEXT = {"random": "random 5-fold, speakers shared", "speaker": "5-fold, speakers held out",
                 "loso": "leave one speaker out", "official": "official split, chosen speakers only"}


def interval(pair) -> str:
    return "-" if pair[0] is None or np.isnan(pair[0]) else f"{pair[0]:.2f} to {pair[1]:.2f}"


def score_rows(results: dict) -> list[tuple]:
    return [(name, "-" if np.isnan(r["r"]) else f"{r['r']:.3f}", interval(r["r_interval"]), f"{100 * r['within_one']:.1f}",
             f"{100 * r['band_average']:.1f}", f"{r['mean_error']:.2f}") for name, r in results.items()]


def print_scores(results: dict) -> None:
    print_table(["model", "correlation", "95% interval", "within 1 point %", "same, bands equal %", "mean error"],
                score_rows(results))


def run_download(args) -> None:
    from p06_baselines.data.speechocean import CREDIT, download

    kv("clips written", download(args.speakers))
    kv("credit", CREDIT)


def run_cache(args) -> None:
    for task in args.task:
        kv(task, tables.build(task, args.speakers, args.jobs).name)


# [S4] what the labels say before any sound is heard
def run_labels(args) -> None:
    table = tables.load("fluency", args.speakers)
    y, out = table.y, {}
    heading(f"What the experts wrote, {len(y)} clips by {len(np.unique(table.group))} speakers ({args.speakers})")
    print_table(["fluency", "clips", "share %"], [(int(v), int(np.sum(y == v)), 100 * float(np.mean(y == v))) for v in np.unique(y)])
    constants = [(c, 100 * metrics.within_one(y, np.full(len(y), float(c))), 100 * metrics.scoring(y, np.full(len(y), float(c)))["band_average"])
                 for c in range(5, 11)]
    heading("Always giving the same answer")
    print_table(["answer", "within 1 point %", "same, bands equal %"], constants)
    out["counts"] = {int(v): int(np.sum(y == v)) for v in np.unique(y)}
    out["always"] = {str(c): {"within_one": w / 100, "band_average": b / 100} for c, w, b in constants}
    out["between_speakers"] = explore.variance_between_speakers(y, table.group)
    out["one_expert"] = explore.expert_agreement(table.extra["experts"])
    heading("People")
    kv("score variance explained by who is speaking", 100 * out["between_speakers"], "%")
    kv("one expert against the median of the other four, r", f"{out['one_expert']['r']:.3f}")
    kv("one expert against the median, within 1 point", 100 * out["one_expert"]["within_one"], "%")
    bakeoff.save_results("labels", out)


def run_fluency(args) -> None:
    models = args.model or (LOSO_MODELS if args.protocol == ["loso"] else MODELS)
    results = bakeoff.evaluate("fluency", args.protocol, models, args.jobs, speakers=args.speakers, features=args.features,
                               fault=args.inject, select=args.select)
    for protocol, scores in results.items():
        heading(f"Fluency, {PROTOCOL_TEXT[protocol]}, features: {args.features}, fault: {args.inject}")
        print_scores(scores)
        if len(scores) > 3:
            kv("picked by its inner score, test clips unseen", bakeoff.chosen_model(scores))
    if args.save:
        bakeoff.save_results(args.save, results)


# [S9] random minus held out
def run_gap(args) -> None:
    results = bakeoff.read_results()["fluency"]
    names, rows, out = [m for m in zoo.REGRESSORS if not m.startswith("always")], [], {}
    heading("What sharing speakers adds: random split minus speakers held out")
    for name in names:
        out[name] = gap = bakeoff.leak_gap(name)
        rows.append((name, results["random"][name]["r"], results["speaker"][name]["r"], f"{gap['r']['gap']:+.3f}",
                     interval(gap["r"]["interval"]), f"{100 * gap['within_one']['gap']:+.1f}"))
    print_table(["model", "r random", "r new speakers", "gap", "95% interval", "gap within 1, points"], rows)
    bakeoff.save_results("gap", out)


def chosen(results: dict | None = None) -> tuple[str, dict]:
    """The headline model and its most common setting under speakers held out."""
    scores = (results or bakeoff.read_results())["fluency"]["speaker"]
    name = bakeoff.chosen_model(scores)
    params = scores[name]["params"]
    return name, max(params, key=params.count)


# [S15] more speakers or a better model?
def run_curve(args) -> None:
    name, params = chosen()
    counts = args.counts or list(explore.SPEAKER_COUNTS)
    jobs = [(name, params, c, f) for c in counts for f in range(bakeoff.OUTER_FOLDS)]
    points, out = run_jobs(explore.learning_curve_point, jobs, args.jobs), []
    for i, count in enumerate(counts):
        mine = points[i * bakeoff.OUTER_FOLDS:(i + 1) * bakeoff.OUTER_FOLDS]
        out.append({"speakers": count, **{f"{side}_{key}": float(np.mean([p[side][key] for p in mine]))
                                          for side in ("train", "new") for key in ("r", "mean_error")}})
    heading(f"Learning curve, {name} {params}, average of {bakeoff.OUTER_FOLDS} folds")
    print_table(["training speakers", "r on training clips", "r on new speakers", "error on training clips", "error on new speakers"],
                [(p["speakers"], p["train_r"], p["new_r"], p["train_mean_error"], p["new_mean_error"]) for p in out])
    bakeoff.save_results("learning_curve", {"model": name, "points": out})


def run_errors(args) -> None:
    """The largest misses, described by measured features. No speaker or clip number is printed."""
    name, _ = chosen()
    table = tables.load("fluency", features="timing")
    test, guess = bakeoff.load_predictions(bakeoff.Job("fluency", "speaker", name, 0))
    truth, miss = table.y[test], guess - table.y[test]
    show = [table.names.index(n) for n in ("syllables per s", "pause share", "pauses", "pitch spread semitones")]
    heading(f"Largest misses on new speakers, {name}")
    worst = np.argsort(-np.abs(miss))[:args.count]
    print_table(["experts", "model", *(table.names[i] for i in show)],
                [(int(truth[i]), f"{guess[i]:.1f}", *(float(table.x[test[i], j]) for j in show)) for i in worst])
    between, within = metrics.between_and_within(truth, guess, table.group[test])
    heading("What the correlation is made of")
    kv("r over the speakers' averages (who is fluent)", f"{between:.3f}")
    kv("r inside a speaker's own 20 answers (which answer was better)", f"{within:.3f}")
    heading("Average miss (model minus experts) per band of the guide")
    bands = [((truth >= a) & (truth <= b), f"{a} to {b}") for a, b in metrics.BANDS]
    print_table(["experts' score", "clips", "average miss", "within 1 point %"],
                [(label, int(m.sum()), f"{miss[m].mean():+.2f}", 100 * metrics.within_one(truth[m], guess[m])) for m, label in bands])
    heading("How each timing feature moves with the score, all clips")
    print_table(["feature", "correlation"], sorted(((n, metrics.correlation(table.y, table.x[:, i])) for i, n in enumerate(table.names)),
                                                    key=lambda row: -abs(row[1])))
    if args.play:
        from p06_baselines.demo import play_clip

        for i in worst:
            play_clip(table.extra["clips"], int(test[i]))

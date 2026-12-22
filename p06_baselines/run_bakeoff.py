"""Commands about digits, sounds and spoken commands with classical models."""
from __future__ import annotations

import numpy as np
import yaml

from p02_features.console import heading, kv, print_table
from p06_baselines import COMMAND_LABELS, CONFIG_DIR, bakeoff, explore, metrics, plots, splits, tables, zoo
from p06_baselines.pool import run_jobs

ESC50_PUBLISHED = {"k-NN": 32.2, "SVM": 39.6, "random forest": 44.3}


def run_train(args) -> None:
    config = yaml.safe_load((CONFIG_DIR / args.config).read_text()) if "/" not in args.config else yaml.safe_load(open(args.config))
    task = config["task"]
    results = bakeoff.evaluate(task, args.protocol or config["protocols"], args.model or config["models"], args.jobs,
                               seed=config["seed"] if args.seed is None else args.seed)
    for protocol, scores in results.items():
        heading(f"{task}, {protocol}")
        rows = [(n, 100 * r["accuracy"], 100 * r["macro_f1"], f"{100 * min(r['per_fold']):.1f} to {100 * max(r['per_fold']):.1f}")
                for n, r in scores.items()]
        print_table(["model", "accuracy %", "macro F1 %", "folds, low to high %"], rows)
        kv("picked by its inner score, test clips unseen", bakeoff.chosen_model(scores))
    if task == "esc50":
        info = tables.load("esc50")
        from p06_baselines.data.esc50 import clips_in_two_folds

        kv("published baselines (Piczak 2015), %", ", ".join(f"{k} {v}" for k, v in ESC50_PUBLISHED.items()))
        kv("clips whose recording sits in two official folds", clips_in_two_folds(info.group, info.extra["source"]))
    if not (args.model or args.protocol) and args.seed is None:
        bakeoff.save_results(task, results)


def run_confusion(args) -> None:
    """The confusion matrix of the chosen model, and its commonest mix-ups."""
    table, protocol = tables.load(args.task), args.protocol or bakeoff.PROTOCOLS[args.task][-1]
    name = args.model or bakeoff.chosen_model(bakeoff.read_results()[args.task][protocol])
    test, guess = bakeoff.load_predictions(bakeoff.Job(args.task, protocol, name, 0))
    labels = {"fsdd": [str(d) for d in range(10)], "commands": list(COMMAND_LABELS)}.get(args.task) or table.extra["classes"]
    matrix = metrics.confusion(table.y[test], guess, len(labels))
    recall = np.diag(matrix) / matrix.sum(axis=1)
    heading(f"{args.task}, {protocol}, {name}: weakest and strongest classes")
    order = np.argsort(recall, kind="stable")
    print_table(["weakest", "right %", "strongest", "right % "], [(labels[a], 100 * recall[a], labels[b], 100 * recall[b])
                                                                  for a, b in zip(order[:5], order[::-1][:5])])
    wrong = matrix - np.diag(np.diag(matrix))
    heading("Commonest mix-ups")
    print_table(["truth", "heard as", "clips"], [(labels[i // len(labels)], labels[i % len(labels)], int(wrong.flat[i]))
                                                for i in np.argsort(-wrong.ravel(), kind="stable")[:8]])
    if args.task != "esc50":
        plots.confusion(matrix, labels, f"{args.task}, {protocol}, {name}", f"confusion_{args.task}")


def run_unsup(args) -> None:
    out, flat = explore.unsupervised()
    heading("FSDD without labels")
    kv("columns", out["columns"])
    kv("components that keep 95% of the variance", out["components_for_95"])
    kv("share kept by the first two", 100 * out["first_two_share"], "%")
    kv("k-means k=10 against digits, adjusted Rand index", f"{out['ari_digit']:.3f}")
    kv("k-means k=6 against speakers, adjusted Rand index", f"{out['ari_speaker']:.3f}")
    kv("PCA then k-NN, official split", 100 * out["pca_knn_official"], "%")
    kv("PCA then k-NN, speaker left out", 100 * out["pca_knn_speaker-out"], "%")
    table = tables.load("fsdd")
    plots.two_colorings(flat, table.y, table.group)
    bakeoff.save_results("unsupervised", out | {"flat": np.round(flat[::5], 2).tolist(), "digit": table.y[::5].tolist(),
                                                "speaker": np.unique(table.group, return_inverse=True)[1][::5].tolist()})


# [S8] the features know who is talking
def run_speaker_id(args) -> None:
    out = {task: explore.name_the_speaker(task) for task in ("fsdd", "fluency")}
    heading("Naming the speaker from the same features")
    print_table(["set", "speakers", "right %", "guessing %"],
                [(t, r["speakers"], 100 * r["accuracy"], 100 * r["chance"]) for t, r in out.items()])
    bakeoff.save_results("speaker_id", out)


def run_findings(args) -> None:
    """Three errors traced back to measured features."""
    from p06_baselines import findings

    stored = bakeoff.read_results()
    weak = findings.weak_readers(bakeoff.chosen_model(stored["fluency"]["speaker"]))
    heading("1. Fluency: weak readers (4 or less) the model likes too much")
    print_table(["group", "clips", "without any pause %", *(f"{f}, median" for f in findings.SHOWN)],
                [(name, g["clips"], 100 * g["no_pause"], *(g[f] for f in findings.SHOWN)) for name, g in weak.items()])
    out = {"weak": weak}
    for number, task in ((2, "fsdd"), (3, "esc50")):
        protocol = bakeoff.PROTOCOLS[task][-1]
        where, rows = findings.mixups(task, bakeoff.chosen_model(stored[task][protocol]))
        labels = [str(d) for d in range(10)] if task == "fsdd" else tables.load(task).extra["classes"]
        heading(f"{number}. {task}: the commonest mix-ups, and how near the two classes are")
        print_table(["truth", "heard as", "clips", "rank among all pairs, 1 = nearest"], [(labels[a], labels[b], k, r) for a, b, k, r in rows])
        kv("pairs of classes", len(where["sorted"]))
        kv("average distance of a clip from its own class's centre", f"{where['own']:.1f}")
        kv("average distance between two classes' centres", f"{where['mean_apart']:.1f}")
        out[task] = {"mixups": [[labels[a], labels[b], k, r] for a, b, k, r in rows], "own": where["own"],
                     "apart": where["mean_apart"], "pairs": len(where["sorted"])}
    bakeoff.save_results("findings", out)


def run_wrong_rate(args) -> None:
    """The official digit test saved at 16 kHz, then read as if it were 8 kHz."""
    from p01_phoneline.io import load_audio
    from p01_phoneline.resample import resample_to
    from p02_features.datasets import fsdd_clips
    from p06_baselines.features import CONFIGS, clip_vector

    table, config = tables.load("fsdd"), CONFIGS["fsdd"]
    train, test = splits.official(table.extra["official"])[0]
    model = zoo.make("logistic L2", {"C": 0.1}).fit(table.x[train], table.y[train])
    clips = [fsdd_clips()[i] for i in test]
    wrong = np.stack([clip_vector(resample_to(load_audio(c.path)[0].astype(np.float64), config.sr, 2 * config.sr), config) for c in clips])
    out = {"right_rate": float(np.mean(model.predict(table.x[test]) == table.y[test])),
           "wrong_rate": float(np.mean(model.predict(wrong.astype(np.float64)) == table.y[test]))}
    heading("Digits saved at 16 kHz and read as 8 kHz, official split, logistic regression")
    kv("right rate", 100 * out["right_rate"], "%")
    kv("wrong rate", 100 * out["wrong_rate"], "%")
    bakeoff.save_results("wrong_rate", out)


def run_c_curve(args) -> None:
    folds = len(splits.leave_one_out(tables.load("fsdd").group))
    points = run_jobs(explore.c_curve_point, [(c, args.gamma, f) for c in explore.C_VALUES for f in range(folds)], args.jobs)
    rows = [(c, *np.mean(points[i * folds:(i + 1) * folds], axis=0)) for i, c in enumerate(explore.C_VALUES)]
    heading(f"RBF SVM on digits, speaker left out, gamma {args.gamma}")
    print_table(["C", "training clips %", "new speakers %"], [(f"{c:g}", 100 * a, 100 * b) for c, a, b in rows])
    bakeoff.save_results("c_curve", {"gamma": args.gamma, "points": [{"C": c, "train": a, "new": b} for c, a, b in rows]})


def run_nine(args) -> None:
    out = explore.nine_or_not()
    heading("Is it a nine? Logistic regression, speaker left out")
    kv("share of nines", 100 * out["share_of_nines"], "%")
    kv("ROC-AUC (guessing gives 0.5)", f"{out['roc_auc']:.3f}")
    kv("average precision (guessing gives the share of nines)", f"{out['average_precision']:.3f}")
    plots.roc_and_pr(out)
    bakeoff.save_results("nine", out)

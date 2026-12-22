"""Looking at the features: learning curves, C, ROC and PR, PCA, clusters, and who is speaking.

What it is: the study plots of the bake-off, each reduced to a few numbers.
Why it exists in a voice agent: two of them explain the leak. PCA shows that
clips group by speaker, and a classifier can name the speaker from the same
features that are meant to hold only the digit or the score.
Deck slides: "Digits, two ways", "More data or a better model?", "ROC and PR".
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from p06_baselines import SEED, metrics, splits, tables, zoo
from p06_baselines.bakeoff import OUTER_FOLDS

SPEAKER_COUNTS = (5, 10, 20, 40, 70, 102)
C_VALUES = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
RARE_DIGIT = 9
KEEP_VARIANCE = 0.95


# [S15] add training speakers and watch both errors
def learning_curve_point(model: str, params: dict, speakers: int, fold: int) -> dict:
    """Error on the training clips and on new speakers, with this many training speakers."""
    table = tables.load("fluency")
    train, test = splits.by_group(table.group, OUTER_FOLDS, SEED)[fold]
    some = np.random.default_rng([SEED, fold]).permutation(np.unique(table.group[train]))[:speakers]
    train = train[np.isin(table.group[train], some)]
    fitted = zoo.make(model, params, regress=True).fit(table.x[train], table.y[train])
    return {"train": metrics.scoring(table.y[train], fitted.predict(table.x[train])),
            "new": metrics.scoring(table.y[test], fitted.predict(table.x[test]))}


# [S15] C trades a simple boundary for a perfect fit
def c_curve_point(c: float, gamma: float, fold: int) -> tuple[float, float]:
    table = tables.load("fsdd")
    train, test = splits.leave_one_out(table.group)[fold]
    fitted = zoo.make("RBF SVM", {"C": c, "gamma": gamma}).fit(table.x[train], table.y[train])
    return tuple(float(np.mean(fitted.predict(table.x[rows]) == table.y[rows])) for rows in (train, test))


# [S16] "is this a nine?" for six unseen speakers
def nine_or_not() -> dict:
    table = tables.load("fsdd")
    truth, score = (table.y == RARE_DIGIT).astype(int), np.zeros(len(table.y))
    for train, test in splits.leave_one_out(table.group):
        model = zoo.make("logistic L2", {"C": 0.1}).fit(table.x[train], truth[train])
        score[test] = model.predict_proba(table.x[test])[:, 1]
    fpr, tpr, _ = roc_curve(truth, score)
    precision, recall, _ = precision_recall_curve(truth, score)
    thin = lambda a: a[np.linspace(0, len(a) - 1, 120).astype(int)].tolist()
    return {"roc_auc": float(roc_auc_score(truth, score)), "average_precision": float(average_precision_score(truth, score)),
            "share_of_nines": float(truth.mean()), "fpr": thin(fpr), "tpr": thin(tpr),
            "precision": thin(precision), "recall": thin(recall),
            "histogram": {k: np.histogram(score[truth == v], bins=40, range=(0, 1))[0].tolist() for k, v in (("nine", 1), ("rest", 0))}}


# [S13] squeeze the columns into two, then color by digit and by speaker
def unsupervised() -> tuple[dict, np.ndarray]:
    table = tables.load("fsdd")
    x = StandardScaler().fit_transform(table.x)
    pca = PCA(random_state=SEED).fit(x)
    kept = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), KEEP_VARIANCE) + 1)
    flat, out = pca.transform(x), {"columns": x.shape[1], "components_for_95": kept,
                                   "first_two_share": float(pca.explained_variance_ratio_[:2].sum())}
    for name, labels in (("digit", table.y), ("speaker", table.group)):
        k = len(np.unique(labels))
        cluster = KMeans(k, n_init=10, random_state=SEED).fit_predict(flat[:, :kept])
        out[f"ari_{name}"] = float(adjusted_rand_score(labels, cluster))
    for name, folds in (("official", splits.official(table.extra["official"])), ("speaker-out", splits.leave_one_out(table.group))):
        model = lambda: make_pipeline(StandardScaler(), PCA(KEEP_VARIANCE, svd_solver="full"), KNeighborsClassifier(5))
        out[f"pca_knn_{name}"] = float(np.mean([np.mean(model().fit(table.x[a], table.y[a]).predict(table.x[b]) == table.y[b])
                                                for a, b in folds]))
    return out, flat[:, :2]


# [S8] the same features, asked who is speaking
def name_the_speaker(task: str) -> dict:
    table = tables.load(task)
    folds = splits.official(table.extra["official"]) if task == "fsdd" else splits.at_random(len(table.y), OUTER_FOLDS, SEED)
    hits = [np.mean(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=200)).fit(table.x[a], table.group[a])
                    .predict(table.x[b]) == table.group[b]) for a, b in folds]
    return {"speakers": len(np.unique(table.group)), "accuracy": float(np.mean(hits)),
            "chance": float(1 / len(np.unique(table.group)))}


def expert_agreement(experts: np.ndarray) -> dict:
    """One expert against the median of the other four, averaged over the five."""
    rest = [np.median(np.delete(experts, i, axis=1), axis=1) for i in range(experts.shape[1])]
    return {"r": float(np.mean([metrics.correlation(rest[i], experts[:, i]) for i in range(len(rest))])),
            "within_one": float(np.mean([metrics.within_one(rest[i], experts[:, i]) for i in range(len(rest))]))}


def variance_between_speakers(score: np.ndarray, speaker: np.ndarray) -> float:
    """Share of the score's variance that a speaker's average explains."""
    within = np.mean([np.var(score[speaker == s]) for s in np.unique(speaker)])
    return float(1 - within / np.var(score))

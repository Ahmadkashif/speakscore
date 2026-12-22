"""Every classical model, with the scaler inside the pipeline and a small search space.

What it is: name -> (model, settings to try). Classifiers and regressors.
Why it exists in a voice agent: a tuned classical model on averaged features is
the bar. A neural net that cannot clear it is not worth its cost.
Deck slides: "One pipeline", "Four kinds of model".
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier

from p06_baselines import SEED

ALWAYS = 8.0                       # the constant answer in the "always say 8" row
TREES = 200


class P4Softmax(ClassifierMixin, BaseEstimator):
    """P4's NumPy softmax regression, wrapped so that it can enter the bake-off. It scales inside."""

    def __init__(self, l2: float = 1e-3, epochs: int = 60):
        self.l2, self.epochs = l2, epochs

    def fit(self, x, y):
        from p04_gradlab.learn.train import TrainConfig, fit

        self.classes_ = np.unique(y)
        self.fitted_ = fit(x, np.searchsorted(self.classes_, y), TrainConfig(l2=self.l2, epochs=self.epochs, seed=SEED),
                           len(self.classes_))
        return self

    def predict_proba(self, x):
        from p04_gradlab.learn.softmax import softmax

        return softmax(self.fitted_.scores(x))

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]


class SpeakerLookup(RegressorMixin, BaseEstimator):
    """The cheat: answer with the speaker's average training score. It never hears the clip."""

    def fit(self, speaker, y):
        self.overall_ = float(np.mean(y))
        self.average_ = {s: float(np.mean(y[speaker == s])) for s in np.unique(speaker)}
        return self

    def predict(self, speaker):
        return np.array([self.average_.get(s, self.overall_) for s in speaker])


# [S10] the scaler is a step of the model, so it only ever sees training rows
def scaled(model) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def plain(model) -> Pipeline:
    return Pipeline([("model", model)])


CLASSIFIERS = {
    "dummy": (lambda: plain(DummyClassifier(strategy="most_frequent")), [{}]),
    "k-NN": (lambda: scaled(KNeighborsClassifier()), [{"n_neighbors": k} for k in (1, 3, 5, 9)]),
    "P4 softmax": (lambda: plain(P4Softmax()), [{"l2": v} for v in (1e-3, 1e-2)]),
    "logistic L2": (lambda: scaled(LogisticRegression(max_iter=300)), [{"C": c} for c in (0.01, 0.1, 1.0)]),
    "logistic L1": (lambda: scaled(LogisticRegression(l1_ratio=1.0, solver="saga", max_iter=60, tol=1e-2, random_state=SEED)),
                    [{"C": c} for c in (0.1, 1.0)]),
    "linear SVM": (lambda: scaled(SVC(kernel="linear")), [{"C": c} for c in (0.001, 0.01, 0.1)]),
    "RBF SVM": (lambda: scaled(SVC()), [{"C": c, "gamma": g} for c in (3.0, 30.0) for g in (0.001, 0.003, 0.01)]),
    "tree": (lambda: plain(DecisionTreeClassifier(random_state=SEED)), [{"max_depth": d} for d in (5, 10, 20)]),
    "random forest": (lambda: plain(RandomForestClassifier(TREES, random_state=SEED)),
                      [{"max_features": m} for m in ("sqrt", 0.2)]),
    "boosting": (lambda: plain(HistGradientBoostingClassifier(random_state=SEED, early_stopping=False)),
                 [{"max_iter": 60, "max_leaf_nodes": leaves, "max_features": 0.3} for leaves in (7, 15)]),
}

REGRESSORS = {
    "always the mean": (lambda: plain(DummyRegressor()), [{}]),
    "always 8": (lambda: plain(DummyRegressor(strategy="constant", constant=ALWAYS)), [{}]),
    "k-NN": (lambda: scaled(KNeighborsRegressor()), [{"n_neighbors": k} for k in (5, 10, 20, 40)]),
    "ridge": (lambda: scaled(Ridge()), [{"alpha": a} for a in (10.0, 100.0, 1000.0, 3000.0)]),
    "SVR": (lambda: scaled(SVR()), [{"C": c, "gamma": g} for c in (1.0, 5.0) for g in (0.0005, 0.002, 0.006)]),
    "random forest": (lambda: plain(RandomForestRegressor(TREES, random_state=SEED, min_samples_leaf=3)),
                      [{"max_features": m} for m in (0.1, 0.3)]),
    "boosting": (lambda: plain(HistGradientBoostingRegressor(random_state=SEED, early_stopping=False)),
                 [{"max_iter": n, "max_leaf_nodes": 7, "learning_rate": 0.05, "max_features": 0.3} for n in (100, 300)]),
}
CHEAT = "speaker lookup"


def make(name: str, params: dict | None = None, regress: bool = False):
    build = (REGRESSORS if regress else CLASSIFIERS)[name][0]
    return build().set_params(**{f"model__{k}": v for k, v in (params or {}).items()})


def settings(name: str, regress: bool = False) -> list[dict]:
    return (REGRESSORS if regress else CLASSIFIERS)[name][1]

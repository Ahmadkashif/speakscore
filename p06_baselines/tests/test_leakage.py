"""The leaks: closed in the normal path, visible when switched on."""
import numpy as np
import pytest

from p06_baselines import bakeoff, splits, zoo
from p06_baselines.bakeoff import Job


def job(**k):
    return Job("fluency", k.pop("protocol", "speaker"), k.pop("model", "ridge"), k.pop("fold", 0), **k)


def test_test_rows_cannot_change_the_fit(stub):
    """Ruin every test row: the settings and the inner score must not move."""
    train, test = bakeoff.outer_folds(stub, "fluency", "speaker")[0]
    clean = bakeoff.tune(job(), stub, train)
    stub.x[test], stub.y[test] = 1e6, -50
    assert bakeoff.tune(job(), stub, train) == clean


def test_scaler_is_fitted_on_training_rows_only(stub):
    train, _ = bakeoff.outer_folds(stub, "fluency", "speaker")[0]
    model = zoo.make("ridge", {"alpha": 10.0}, True).fit(stub.x[train], stub.y[train])
    assert np.allclose(model.named_steps["scale"].mean_, stub.x[train].mean(axis=0))


def test_inner_folds_hold_speakers_out(stub):
    train, _ = bakeoff.outer_folds(stub, "fluency", "speaker")[0]
    assert splits.shared_groups(bakeoff.inner_folds(stub, job(), train), stub.group[train]) == 0


def test_random_split_flatters_a_model_that_knows_voices(stub):
    out = bakeoff.evaluate("fluency", ["random", "speaker"], ["k-NN"], workers=1)
    assert out["random"]["k-NN"]["r"] > out["speaker"]["k-NN"]["r"] + 0.1


def test_lookup_cheat_wins_random_and_has_nothing_on_new_speakers(stub):
    out = bakeoff.evaluate("fluency", ["random", "speaker"], [zoo.CHEAT], workers=1)
    assert out["random"][zoo.CHEAT]["r"] > 0.8
    assert np.isnan(out["speaker"][zoo.CHEAT]["r"])


def test_leak_speaker_fault_uses_the_random_split(stub):
    wrong = bakeoff.run_fold(job(fault="leak-speaker"))
    right = bakeoff.run_fold(job(protocol="random"))
    assert np.array_equal(wrong["test"], right["test"])


def test_leak_select_picks_columns_with_test_rows():
    """On pure noise, picking columns with every row finds a signal that is not there."""
    from p06_baselines import tables

    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(80, 2000)), rng.normal(size=80)
    group = np.repeat(np.arange(20), 4).astype(str)
    score = {}
    for fault in ("none", "leak-select"):
        guess = np.zeros(80)
        for train, test in splits.by_group(group, 5, 6):
            t = tables.Table(x.copy(), y, group, [], {})
            bakeoff.prepare(job(select=True, fault=fault), t, train)
            guess[test] = zoo.make("ridge", {"alpha": 10.0}, True).fit(t.x[train], y[train]).predict(t.x[test])
        score[fault] = np.corrcoef(y, guess)[0, 1]
    assert score["leak-select"] > 0.4 and score["none"] < 0.3


def test_unknown_protocol_is_refused(stub):
    with pytest.raises(ValueError):
        bakeoff.outer_folds(stub, "fluency", "lucky")


def test_chosen_model_ignores_test_scores():
    results = {"ridge": {"inner_score": -1.0, "r": 0.1}, "SVR": {"inner_score": -2.0, "r": 0.9},
               "always 8": {"inner_score": 0.0, "r": None}, zoo.CHEAT: {"inner_score": float("nan"), "r": 1.0}}
    assert bakeoff.chosen_model(results) == "ridge"

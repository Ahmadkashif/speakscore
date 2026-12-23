"""The lecture's first loss, a short training run, and the stored full runs."""
import math

import pytest

from p06_baselines import bakeoff, makemore


def test_pairs_by_hand():
    x, y = makemore.pairs(["ab"])
    assert x.tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 2]] and y.tolist() == [1, 2, 0]


@pytest.fixture
def few_names(monkeypatch):
    monkeypatch.setattr(makemore, "corpus", lambda name: [a + b + c for a in "abcdemn" for b in "aeiou" for c in ("n", "na", "ra", "")])


def test_calm_softmax_starts_near_ln27(few_names):
    wild, calm = (makemore.train(s, "names", 5)[1]["first_loss"] for s in ("original", "softmax"))
    assert calm == pytest.approx(math.log(27), abs=0.4) and wild > 3 * calm


def test_training_learns_and_repeats(few_names):
    (net, a), (_, b) = makemore.train("batchnorm", "names", 300), makemore.train("batchnorm", "names", 300)
    assert a == b and a["train"] < 2.6
    assert makemore.sample(net, 5) == makemore.sample(net, 5)


@pytest.mark.parametrize("stage", makemore.STAGES)
def test_full_runs_match_the_lecture(stage):
    assert bakeoff.read_results()["makemore_names"][stage]["dev"] == pytest.approx(makemore.LECTURE_DEV_LOSS[stage], abs=0.02)

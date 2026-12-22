"""The scores are what they say they are, checked against scikit-learn and by hand."""
import numpy as np
import pytest
from sklearn.metrics import f1_score

from p06_baselines import metrics


def test_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    truth, guess = rng.integers(0, 5, 400), rng.integers(0, 5, 400)
    ours = metrics.classification(truth, guess, 5)
    assert ours["macro_f1"] == pytest.approx(f1_score(truth, guess, average="macro"))
    assert ours["micro_f1"] == pytest.approx(ours["accuracy"])


def test_correlation_matches_numpy_and_constant_is_nan():
    rng = np.random.default_rng(1)
    a = rng.normal(size=50)
    b = a + rng.normal(size=50)
    assert metrics.correlation(a, b) == pytest.approx(np.corrcoef(a, b)[0, 1])
    assert np.isnan(metrics.correlation(a, np.ones(50)))


def test_within_one_rounds_first():
    truth = np.array([8.0, 8.0, 8.0, 8.0])
    assert metrics.within_one(truth, np.array([9.4, 9.5, 6.5, 6.4])) == 0.5


def test_whole_score_stays_on_the_scale():
    assert metrics.whole_score(np.array([-3.0, 11.2, 7.5])).tolist() == [0, 10, 8]


def test_band_average_counts_rare_bands_equally():
    truth, guess = np.array([9.0] * 97 + [2.0] * 3), np.full(100, 9.0)
    out = metrics.scoring(truth, guess)
    assert out["within_one"] == 0.97 and out["band_average"] == 0.5


def test_between_and_within_come_apart():
    speaker = np.repeat(np.arange(10), 6)
    average = np.repeat(np.arange(10.0), 6)
    wiggle = np.tile([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], 10)
    between, within = metrics.between_and_within(average + wiggle, average - wiggle, speaker)
    assert between == pytest.approx(1) and within == pytest.approx(-1)


def test_speaker_bootstrap_is_wider_than_clip_bootstrap():
    rng = np.random.default_rng(2)
    speaker = np.repeat(np.arange(20), 20)
    y = np.repeat(rng.normal(size=20), 20) + 0.1 * rng.normal(size=400)
    wide = metrics.speaker_bootstrap(speaker, lambda r: y[r].mean(), 300)
    narrow = metrics.speaker_bootstrap(np.arange(400), lambda r: y[r].mean(), 300)
    assert wide[1] - wide[0] > 2 * (narrow[1] - narrow[0])

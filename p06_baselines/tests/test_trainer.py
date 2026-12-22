"""The loop: resume to the same bits, sane start, and three bugs that show."""
import json
import math

import numpy as np
import pytest
import torch

from p06_baselines.mlp import BANDS, CLASSES, FRAMES, FIRST_LOSS, MLP, look_inside
from p06_baselines import ablate
from p06_baselines.trainer import Pictures, TrainConfig, best_model, make_model, measure, rate, train

SMALL = TrainConfig(hidden=32, batch=32, epochs=6, lr=1e-2)


def pictures(n: int, seed: int) -> Pictures:
    """Each class is a bright band, with noise on top."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, CLASSES, n)
    x = rng.normal(size=(n, BANDS, FRAMES)).astype(np.float32)
    x[np.arange(n), 3 * y] += 2.0
    return Pictures(x, torch.from_numpy(y), torch.zeros(1, BANDS, 1), torch.ones(1, BANDS, 1))


@pytest.fixture(scope="module")
def data():
    return pictures(384, 0), pictures(200, 1)


def test_stop_and_resume_gives_the_same_bits(data, tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    whole = train(SMALL, data=data[0], val=data[1], where=tmp_path / "a")
    train(SMALL, stop_after=2, data=data[0], val=data[1], where=tmp_path / "b")
    torch.manual_seed(999)                                   # another program ran in between
    resumed = train(SMALL, data=data[0], val=data[1], where=tmp_path / "b")
    assert resumed == whole
    a, b = (best_model(SMALL, tmp_path / d).state_dict() for d in "ab")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert json.loads(json.dumps(whole)) == whole


def test_first_loss_is_near_ln12(data):
    for norm in ("none", "batch", "layer"):
        config = SMALL.with_(norm=norm)
        assert measure(make_model(config), data[1], config)[0] == pytest.approx(math.log(12), rel=0.05)
    bad = SMALL.with_(norm="none", init="bad")
    assert measure(make_model(bad), data[1], bad)[0] > 10 * FIRST_LOSS


def test_memorizes_one_batch(data):
    assert ablate.overfit(SMALL, data[0], 150)[-1] < 0.01


def test_bugs_show(data, tmp_path):
    def run(name, **changes):
        (tmp_path / name).mkdir()
        return train(SMALL.with_(**changes), data=data[0], val=data[1], where=tmp_path / name)["history"]
    good, shuffled = run("good"), run("shuffled", bug="shuffled-labels")
    assert good[-1]["val_accuracy"] > 0.8 and shuffled[-1]["val_accuracy"] < 0.4
    assert run("grad", bug="no-zero-grad") != good and run("bn", bug="bn-train-mode") != good
    assert run("blind", zero_input=True)[-1]["val_accuracy"] < 0.25


def test_early_stopping(data, tmp_path):
    out = train(SMALL.with_(bug="shuffled-labels", epochs=30, patience=2), data=data[0], val=data[1], where=tmp_path)
    assert out["epoch"] == out["best_epoch"] + 2 < 30


def test_schedules():
    c = TrainConfig(lr=1.0)
    assert rate(c, 0, 100) == 1.0 and rate(c, 100, 100) == pytest.approx(0)
    w = c.with_(schedule="warmup-cosine")
    assert rate(w, 0, 100) == pytest.approx(0.1) and rate(w, 9, 100) == pytest.approx(1.0)


def test_run_id_follows_the_config():
    assert SMALL.run_id == TrainConfig(hidden=32, batch=32, epochs=6, lr=1e-2).run_id != SMALL.with_(lr=0.5).run_id


def test_kaiming_keeps_the_spread_and_bad_does_not(data):
    x, y = data[0].batch(np.arange(128)), data[0].y[:128]
    kept, blown = (look_inside(MLP(hidden=256, norm="none", dropout=0.0, init=i).train(), x, y) for i in ("kaiming", "bad"))
    assert 0.3 < kept[1]["activation_spread"] / kept[0]["activation_spread"] < 2
    assert blown[1]["activation_spread"] > 5 * blown[0]["activation_spread"]


def test_run_list_has_eight_single_changes():
    assert len({c.run_id for c in ablate.RUNS.values()}) == len(ablate.RUNS) >= 8
